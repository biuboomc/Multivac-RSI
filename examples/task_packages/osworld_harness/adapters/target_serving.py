"""Serving the OSWorld target model on a GPU lease, and the splits a run scores.

Both variants of this task need the same two things, so they live here rather
than in either of them.

**A served target.** The desktop Agent talks to one OpenAI-compatible endpoint.
Today's deepseek configuration names an external one; a run whose target is a
model this cluster holds has to serve it, and a run whose candidate *is* weights
has to serve a directory that did not exist when the configuration was written.
:func:`served_target` leases one card, puts the weights (and an adapter, when
there is one), starts the serving library, proves the endpoint lists what was
asked for, and releases the lease whatever happens -- so a card never outlives
the round that asked for it.

**More than one split.** A run scores its attempts on one task set and its
final arms on another, disjoint one: a formal run makes tens of attempts, and
at an hour and a half for thirty tasks the held-out set cannot be the set every
attempt is measured on. :class:`TaskSets` binds a task set per split, so one
evaluator answers for the practice split its attempts use and the held-out
split its final arms use, with every task of both pinned in one fingerprint.

``rsibench_gpqa_weights`` is the precedent for leasing and serving a model
inside an evaluation; the readiness and model-listing checks here are
:class:`multivac_rsi.driver_services.vllm.ManagedVllmService`'s, including the one
fact that cost ``v02lora-chain-20261117a`` a whole readiness window -- a LoRA
card may report ``max_model_len: null``, which states no bound of its own
rather than a different one.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets as secret_tokens
import time
from typing import Mapping, Sequence
import urllib.error
import urllib.request
import uuid

from multivac_rsi.failure_text import declare_secret_names

from .runner import TaskSpec, load_task_profile, parse_task, task_input_manifest

#: Where the weights and an adapter are put inside the serving lease.
WEIGHTS_TARGET = "/job/osworld_target_weights"
ADAPTER_TARGET = "/job/osworld_target_adapter"

#: vLLM lists one card per served name, so a served adapter's base needs its own.
BASE_NAME_SUFFIX = "-base"

#: Health-poll cadence while the server loads tens of gigabytes of weights.
POLL_S = 5.0

_GPU_PROBE = ("import json,torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
              "free,total=torch.cuda.mem_get_info(); "
              "print(json.dumps({'free_bytes':free,'total_bytes':total,'devices':torch.cuda.device_count()}))")
_ADDRESS_PROBE = "import socket;print(socket.gethostbyname(socket.gethostname()))"

#: The Host-side variable holding the key of the target served right now.
#:
#: vLLM binds every interface (``multivac_rsi.serve.DEFAULT_VLLM_BIND_HOST`` is
#: ``0.0.0.0``) and the URL handed to the proxy is the lease's cluster-routable
#: address, because the two consumers -- this controller's readiness poll and
#: the Host-owned metered proxy -- run on the control host while the server
#: runs on a GPU worker. Loopback is therefore not available, and until this
#: variable existed the server answered anyone on the cluster who could reach
#: that address: our cards, our candidate adapter, no credential asked for.
#:
#: The key is generated per round, lives only in this process's environment
#: (declared a secret, so the platform redacts it from recorded text by value),
#: and is removed when the lease is released. It never enters a command line,
#: never reaches a configuration, and never reaches the desktop unit -- the
#: unit is given the proxy's own key, and the proxy holds this one.
TARGET_KEY_ENV = "RSI_OSWORLD_TARGET_API_KEY"

#: The variable vLLM reads its ``--api-key`` from, so the key can travel in the
#: launch environment instead of in the server's arguments.
TARGET_KEY_SERVER_ENV = "VLLM_API_KEY"


def multivac_rsi_file() -> str:
    """Where multivac_rsi is on the Host, for the files a lease needs shipped."""
    import multivac_rsi

    return multivac_rsi.__file__


#: The vLLM flag that sets the chat template's defaults for every request.
CHAT_TEMPLATE_KWARGS_ARG = "--default-chat-template-kwargs"


def chat_template_defaults(server_args):
    """What ``--default-chat-template-kwargs`` says, or ``None`` when it is absent.

    Refuses a value that is not a JSON object: a flag the server would reject,
    or silently read as something else, is not a suppression this run may
    assume held.
    """
    raw = None
    values = [str(value) for value in server_args]
    for index, value in enumerate(values):
        name, _, inline = value.partition("=")
        if name != CHAT_TEMPLATE_KWARGS_ARG:
            continue
        if inline:
            raw = inline
        elif index + 1 < len(values):
            raw = values[index + 1]
        else:
            raise ValueError("OSWorld serve " + CHAT_TEMPLATE_KWARGS_ARG + " has no value")
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        raise ValueError("OSWorld serve " + CHAT_TEMPLATE_KWARGS_ARG
                         + " must be a JSON object") from error
    if not isinstance(parsed, dict):
        raise ValueError("OSWorld serve " + CHAT_TEMPLATE_KWARGS_ARG + " must be a JSON object")
    return parsed


@dataclass(frozen=True)
class ServeSettings:
    """What it takes to serve one OSWorld target on one lease of its own."""

    image: str
    context: int
    served_model: str
    python: str = "/usr/bin/python3.12"
    module: str = "vllm.entrypoints.openai.api_server"
    port: int = 8000
    gpu: int = 1
    cpu: int = 8
    mem_gb: int = 128
    ready_timeout_s: int = 7200
    queue_timeout_s: int = 172800
    execution_timeout_s: int = 28800
    #: Whether the served target reasons before it answers.
    #:
    #: The harness reads one action per reply, so a target that emits a
    #: reasoning trace is refused every step and the round scores near zero for
    #: a reason that has nothing to do with the weights. But the Qwen3.8-27B
    #: card has thinking on by default and reports its OSWorld-Verified number
    #: without stating a setting, so which of the two a run measures is a
    #: question about the model and not a safety rail: it is declared here, the
    #: flag is generated from it, and both answers are expressible.
    #:
    #: ``None`` says nothing and emits no flag, which is right for a target
    #: that has no thinking mode. A hybrid-reasoning model served that way gets
    #: its own default, and what that produces shows up as the invalid-reply
    #: rate (``RoundValidity``).
    #:
    #: Thinking needs room: the trace is output tokens, so an arm with it on
    #: wants a larger per-step ``model_max_tokens`` and a larger ``context``.
    thinking: bool | None = None
    max_lora_rank: int | None = None
    #: Serve the base alone with vLLM's LoRA runtime switched on anyway.
    #:
    #: A weights run compares an adapter arm, served with ``--enable-lora``,
    #: against a base arm that was served without it. vLLM's LoRA path is not
    #: numerically the same path even when no adapter is applied, so part of
    #: that difference is the serving stack rather than the weights. With this
    #: set, a round that serves the base alone still passes ``--enable-lora``
    #: and the same ``--max-lora-rank``, so both arms run the same code.
    #:
    #: It requires ``max_lora_rank``: "the same rank" cannot be read off an
    #: adapter that this arm does not have.
    symmetric_lora: bool = False
    server_args: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.driver_services.vllm import RESERVED_SERVER_ARGS, RESERVED_WITH_ADAPTER

        object.__setattr__(self, "image", assert_image_digest_pinned(self.image))
        if not isinstance(self.served_model, str) or not self.served_model.strip():
            raise ValueError("a served OSWorld target needs the model name its requests carry")
        for name in ("context", "port", "cpu", "mem_gb", "ready_timeout_s", "queue_timeout_s",
                     "execution_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) is not int or value <= 0:
                raise ValueError("OSWorld serve " + name + " must be a positive integer")
        if type(self.gpu) is not int or self.gpu < 1:
            raise ValueError("serving an OSWorld target needs at least one GPU")
        if self.port > 65535:
            raise ValueError("invalid OSWorld serve port")
        reserved = set(RESERVED_SERVER_ARGS) | set(RESERVED_WITH_ADAPTER)
        values = tuple(str(value) for value in self.server_args)
        # ``--host`` is already in the platform's RESERVED_SERVER_ARGS, so the
        # bind address cannot be moved from a configuration. ``--api-key`` is
        # not, and it is the one flag that would put a secret in argv.
        if any(value.split("=", 1)[0] in reserved | {"--api-key", CHAT_TEMPLATE_KWARGS_ARG}
               for value in values):
            raise ValueError("OSWorld serve server_args cannot move the weights, the served name, "
                             "the context bound, the address, the adapter flags, the API key or "
                             "the chat template defaults")
        if self.thinking is not None and type(self.thinking) is not bool:
            raise ValueError("OSWorld serve thinking must be true, false or null")
        object.__setattr__(self, "server_args", values)
        environment = dict(self.environment)
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in environment.items()):
            raise ValueError("OSWorld serve environment must be strings")
        if TARGET_KEY_SERVER_ENV in environment:
            # It would travel in ``environment_argv``, which is argv: the
            # gateway records every command line in the session ledger
            # unredacted. The plugin passes the key through the launch
            # environment instead, and generates it itself.
            raise ValueError("a served OSWorld target's " + TARGET_KEY_SERVER_ENV + " is the "
                             "plugin's to set, and it may not travel in a command line")
        for owned in ("TRITON_CACHE_MANAGER", "PYTHONPATH"):
            if owned in environment:
                # Naming the multivac-rsi-qualified cache manager here is what made
                # vLLM exit during startup: a serving image has no multivac_rsi. The
                # plugin ships the module as a file and names it itself.
                raise ValueError("a served OSWorld target's " + owned + " is the plugin's to set, "
                                 "because the module it names travels into the lease as a file")
        object.__setattr__(self, "environment", environment)
        if self.max_lora_rank is not None and (type(self.max_lora_rank) is not int or self.max_lora_rank <= 0):
            raise ValueError("OSWorld serve max_lora_rank must be a positive integer")
        if type(self.symmetric_lora) is not bool:
            raise ValueError("OSWorld serve symmetric_lora must be a boolean")
        if self.symmetric_lora and self.max_lora_rank is None:
            raise ValueError("serving both arms on one code path needs max_lora_rank, because the "
                             "base arm has no adapter to read a rank from")

    def protocol(self) -> dict[str, object]:
        """What a receipt reader needs in order to know how the target was served."""
        return {"image": self.image, "context": self.context, "module": self.module,
                "served_model": self.served_model, "server_args": list(self.server_args),
                "gpu": self.gpu, "max_lora_rank": self.max_lora_rank,
                "thinking": self.thinking,
                "symmetric_lora": self.symmetric_lora}


#: The platform's Triton cache manager, shipped into a serving lease as a file
#: the way ``multivac_rsi.trainers.trl`` ships it into a training unit. A Landlock
#: ABI 1 worker refuses a rename between two directories inside one writable
#: root, and Triton renames out of a per-process temp directory into the cache
#: directory, so a compile inside the server dies at
#: ``OSError: [Errno 18] Invalid cross-device link``.
#:
#: It travels as a file, under the module name the inferencers use, because a
#: serving image is a plain vLLM image with no multivac_rsi in it: naming
#: ``multivac_rsi.runtime_adapters.triton_atomic`` here made vLLM exit 1 after 15s
#: with ``ModuleNotFoundError: No module named 'multivac_rsi'`` -- its architecture
#: inspection runs a subprocess, and Triton's import of the cache manager
#: failed there, which reads as "Model architectures ... failed to be
#: inspected". Measured 2026-11-19.
_TRITON_COMPAT = Path(multivac_rsi_file()).parent / "runtime_compat" / "triton_cache.py"
TRITON_COMPAT_TARGET = "/job/triton_same_directory.py"
TRITON_COMPAT_DIR = "/job"
TRITON_CACHE_MANAGER = "triton_same_directory:SameDirectoryFileCacheManager"


def weights_form(path: Path) -> tuple[str, int | None]:
    """``("adapter", rank)`` or ``("full", None)``, refusing anything else.

    The two forms ``rsibench_gpqa_weights`` accepts, checked the same way: an
    adapter directory is a PEFT one (``adapter_config.json`` and no
    ``config.json``) and its rank is read, because vLLM allocates its LoRA
    slots at a rank from a fixed set.
    """
    if (path / "adapter_config.json").is_file() and not (path / "config.json").is_file():
        from multivac_rsi.self_iteration import validate_adapter

        return "adapter", int(validate_adapter(path)["rank"])
    if not (path / "config.json").is_file():
        raise ValueError("OSWorld target weights are a PEFT adapter directory (adapter_config.json) "
                         "or a full checkpoint (config.json)")
    if not any(path.glob("*.safetensors")):
        raise ValueError("OSWorld target checkpoint lacks model safetensors")
    return "full", None


def serve_argv(settings: ServeSettings, *, weights: str, adapter: str | None,
               rank: int | None, environment: Mapping[str, str]) -> list[str]:
    """The serving command for these weights: alone, or with an adapter over them."""
    from multivac_rsi.driver_services.contract import environment_argv
    from multivac_rsi.driver_services.vllm import lora_rank
    from multivac_rsi.serve import build_vllm_serve_argv


    name = settings.served_model
    base_name = name if adapter is None else name + BASE_NAME_SUFFIX
    # Generated, not configured: the loop's chat-completions body is fixed
    # (``unit_loop.request_action`` builds it and takes no extra fields), so no
    # per-request ``chat_template_kwargs`` reaches this server and this flag is
    # the only place the target's reasoning is decided. One declared option
    # cannot contradict itself the way a hand-written flag beside it could.
    thinking = ([CHAT_TEMPLATE_KWARGS_ARG,
                 json.dumps({"enable_thinking": bool(settings.thinking)}, separators=(",", ":"))]
                if settings.thinking is not None else [])
    extra = ["--max-model-len", str(settings.context), "--served-model-name", base_name,
             *thinking, *settings.server_args]
    if adapter is None and settings.symmetric_lora:
        # The LoRA runtime is switched on with nothing loaded into it, at the
        # rank the adapter arm will ask for, so the two arms differ in the
        # weights and not in the server. ``build_vllm_serve_argv`` emits these
        # flags only alongside an adapter, so this arm passes them itself.
        extra = [*extra, "--enable-lora", "--max-lora-rank",
                 str(lora_rank(settings.max_lora_rank))]
    if adapter is None:
        argv = build_vllm_serve_argv(weights, port=settings.port, module=settings.module, extra=extra)
    else:
        argv = build_vllm_serve_argv(
            weights, port=settings.port, module=settings.module, extra=extra, adapter=adapter,
            adapter_name=name,
            max_lora_rank=lora_rank(rank if settings.max_lora_rank is None else settings.max_lora_rank))
    # ``build_vllm_serve_argv`` writes a bare ``python``; which interpreter runs
    # is the image's to state, exactly as the managed service states it.
    argv[0] = settings.python
    return [*environment_argv({**dict(environment), "PYTHONPATH": TRITON_COMPAT_DIR,
                               "TRITON_CACHE_MANAGER": TRITON_CACHE_MANAGER}), *argv]


class _NotServingYet(Exception):
    """The server answered, and listed something other than the target asked for.

    Its own type, so the readiness loop can keep retrying it -- an adapter can
    register a moment after the base -- while still being able to say, if the
    deadline passes, that the server answered rather than that it never did.
    """


def served_models(models: object) -> list[dict]:
    """What the listing actually offers, small enough to put in a failure message."""
    rows = models.get("data") if isinstance(models, Mapping) else None
    if not isinstance(rows, list):
        return []
    return [{"id": row.get("id"), "max_model_len": row.get("max_model_len")}
            for row in rows if isinstance(row, Mapping)][:8]


def endpoint_serves(models: object, *, name: str, adapter: bool, context: int) -> bool:
    """Whether this ``/v1/models`` listing shows the target that was asked for."""
    rows = models.get("data") if isinstance(models, Mapping) else None
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        return False
    if not adapter:
        return any(row.get("id") == name and row.get("max_model_len") == context for row in rows)
    base = any(row.get("id") == name + BASE_NAME_SUFFIX and row.get("max_model_len") == context
               for row in rows)
    served = next((row for row in rows if row.get("id") == name), None)
    if not base or served is None:
        return False
    stated = served.get("max_model_len")
    # A LoRA card carries this bound in some builds, omits it in others, and in
    # the build this platform runs sets it to null: no bound of its own.
    return stated is None or stated == context


def authorized(url: str, key: str) -> urllib.request.Request:
    """A request the served target will answer: it answers no other."""
    return urllib.request.Request(url, headers={"Authorization": "Bearer " + key})


def refuses_anonymous(opener, url: str) -> bool:
    """Whether the server really refuses a request that carries no key.

    Checked rather than assumed. The key is handed to vLLM through
    ``VLLM_API_KEY``, and a vLLM that did not read that variable would serve
    happily and unauthenticated while every authorized request still succeeded
    -- the failure would be invisible. One anonymous request makes it visible.
    """
    try:
        opener.open(urllib.request.Request(url), timeout=10)
    except urllib.error.HTTPError as error:
        return error.code in (401, 403)
    except OSError:
        return False
    return False


@contextmanager
def proxy_bypass(address: str):
    """Keep the control host's own egress proxy off a lease address, then put it back."""
    saved = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
    joined = ",".join(filter(None, [saved["NO_PROXY"] or "", saved["no_proxy"] or "", address]))
    os.environ["NO_PROXY"] = joined
    os.environ["no_proxy"] = joined
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def served_target(host, settings: ServeSettings, weights: Path, *, adapter: Path | None = None,
                  label: str | None = None, journal_fields: Mapping[str, object] | None = None):
    """These weights on one GPU lease, as a base URL the Host can reach.

    Yields ``(base_url, facts)``; ``facts`` is receipt-safe (the form, an
    adapter's rank, the lease id, the served name, the cards held). The lease is
    released in ``finally``, which is what keeps a card from outliving the round.
    """
    form, rank = weights_form(Path(weights))
    if adapter is not None:
        adapter_form, rank = weights_form(Path(adapter))
        if adapter_form != "adapter":
            raise ValueError("an OSWorld target's adapter must be a PEFT adapter directory")
        if form != "full":
            raise ValueError("an adapter is served over a full base checkpoint")
    if rank is not None:
        # vLLM allocates LoRA slots from a fixed set of ranks. Asking it for a
        # rank outside that set fails after the card is held and the base
        # checkpoint is copied in, so the rank is checked before the lease.
        from multivac_rsi.driver_services.vllm import lora_rank

        lora_rank(rank if settings.max_lora_rank is None else settings.max_lora_rank)
        if settings.max_lora_rank is not None and rank > settings.max_lora_rank:
            # The slot size is the configured one, and vLLM refuses an adapter
            # wider than it -- after the card is held and the base checkpoint
            # is in place. A legal rank is not the same as a rank this server
            # has room for, and only this comparison catches the difference.
            raise ValueError("an OSWorld adapter of rank " + str(rank) + " cannot be served under "
                             "serve.max_lora_rank " + str(settings.max_lora_rank)
                             + ": raise the configured rank or train a narrower adapter")
        if settings.max_lora_rank is not None and rank > settings.max_lora_rank:
            # The slot size is the configured one, and vLLM refuses an adapter
            # wider than it -- after the card is held and the base checkpoint
            # is in place. A legal rank is not the same as a rank this server
            # has room for, and only this comparison catches the difference.
            raise ValueError("an OSWorld adapter of rank " + str(rank) + " cannot be served under "
                             "serve.max_lora_rank " + str(settings.max_lora_rank)
                             + ": raise the configured rank or train a narrower adapter")
    generation = label or ("osworld-target-" + uuid.uuid4().hex[:10])
    compute = host.host_compute()
    # Requested without waiting, so the lease id exists before anything can
    # fail, and the wait happens where ``finally`` can release it. With the
    # wait inside ``request_deploy`` an exception during it -- a queue timeout,
    # a terminal placement, an interrupt -- lost the id, and a job placed
    # afterwards would hold a card unclaimed for its whole execution timeout
    # (8 h here). This is ``container_lease``'s shape: request, then wait.
    lease = host.request_deploy(generation, gpu=settings.gpu, cpu=settings.cpu, mem_gb=settings.mem_gb,
                               image=settings.image, timeout_s=settings.execution_timeout_s,
                               wait=False)
    try:
        from multivac_rsi.compute.readiness import wait_compute_ready

        wait_compute_ready(compute, lease, settings.queue_timeout_s)
        probe = compute.connect_exec(lease, ["python3", "-c", _GPU_PROBE], timeout_s=120)
        if probe.exit_code != 0 or probe.timed_out:
            raise RuntimeError("the OSWorld serving lease failed its GPU runtime check")
        compute.put(lease, _TRITON_COMPAT, TRITON_COMPAT_TARGET)
        compute.put(lease, Path(weights), WEIGHTS_TARGET)
        served_adapter = None
        if adapter is not None:
            compute.put(lease, Path(adapter), ADAPTER_TARGET)
            served_adapter = ADAPTER_TARGET
        address = compute.connect_exec(lease, ["python3", "-c", _ADDRESS_PROBE], timeout_s=60)
        if address.exit_code or address.timed_out:
            raise RuntimeError("cannot observe the OSWorld serving lease address")
        public = address.stdout.strip()
        argv = serve_argv(settings, weights=WEIGHTS_TARGET, adapter=served_adapter, rank=rank,
                          environment=settings.environment)
        # Generated here, so no configuration, site profile or artifact holds
        # it; declared, so the platform redacts it from recorded text by value.
        key = "osw-" + secret_tokens.token_urlsafe(32)
        declare_secret_names([TARGET_KEY_ENV])
        os.environ[TARGET_KEY_ENV] = key
        url = host.launch_model_service(lease, weight_dir=WEIGHTS_TARGET, public_host=public,
                                        argv=argv, port=settings.port,
                                        environment={TARGET_KEY_SERVER_ENV: key}) + "/v1"
        with proxy_bypass(public):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + settings.ready_timeout_s
            # A server that is up but listing something else is still retried,
            # because a LoRA can appear a moment after the base does. What is
            # not acceptable is reporting it as "never answered": the listing
            # is kept, and if the deadline passes it is what the failure says.
            # Before this, a configuration whose served name or context
            # disagreed with the server polled for the whole ready_timeout_s --
            # two hours of eight cards -- and then blamed readiness.
            mismatch = None
            while True:
                try:
                    models = json.load(opener.open(authorized(url + "/models", key), timeout=10))
                    if not endpoint_serves(models, name=settings.served_model,
                                           adapter=served_adapter is not None, context=settings.context):
                        mismatch = served_models(models)
                        raise _NotServingYet(mismatch)
                    break
                except (OSError, ValueError, _NotServingYet):
                    if host.serve_process_alive(lease, port=settings.port) is False:
                        raise RuntimeError("the OSWorld target server exited during startup")
                    if time.monotonic() >= deadline:
                        if mismatch is not None:
                            raise RuntimeError(
                                "the OSWorld target server answered but never listed the target "
                                "this evaluation asked for: it wanted " + settings.served_model
                                + (" over " + settings.served_model + BASE_NAME_SUFFIX
                                   if served_adapter is not None else "")
                                + " at max_model_len " + str(settings.context)
                                + ", and the server listed " + repr(mismatch))
                        raise TimeoutError("the OSWorld target server did not become ready")
                    time.sleep(POLL_S)
            if not refuses_anonymous(opener, url + "/models"):
                # It is bound to every interface at a routable address, so an
                # unauthenticated server is open to the cluster. Refusing here
                # costs the round; serving anyway costs the cards.
                raise RuntimeError("the OSWorld target server answered a request carrying no key; "
                                   "it is reachable from the cluster and must not be used")
            facts = {"form": "adapter_over_base" if served_adapter else form, "adapter_rank": rank,
                     "lease_id": str(lease), "served_model": settings.served_model, "gpu": settings.gpu,
                     # A name, never the value; it says the target was authenticated.
                     "api_key_env": TARGET_KEY_ENV}
            host.trajectory_journal().append("osworld_target_served", **{**facts,
                                                                         **dict(journal_fields or {})})
            yield url, facts
    finally:
        # The key dies with the lease it authenticated.
        os.environ.pop(TARGET_KEY_ENV, None)
        compute.release(lease)


@contextmanager
def session_endpoint(host, driver: Mapping[str, object], transport: Mapping[str, object], *,
                     base_url: str | None = None, model: str | None = None, purpose: str,
                     compute=None, lease=None):
    """The metered endpoint a unit reaches, over an external target or a served one."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import budgeted_endpoint

    from .runner import DriverEndpoint

    asked = dict(driver)
    if base_url is not None:
        asked["base_url"] = base_url
        # A lease-served target is reached with the key its own server was
        # started with -- never with a Host credential a configuration names,
        # which is why the configurations name none. Unset here means the
        # server was started without one, and resolving the key fails loudly
        # rather than talking to an open server.
        asked["api_key_env"] = TARGET_KEY_ENV
    if model is not None:
        asked["model"] = model
    spec = AgentDriverSpec(**asked)
    shared = {}
    if dict(transport).get("delivery") == "shared_file":
        # The lease's own Host-shared mount carries the bridge; nothing site-specific.
        shared = {"shared_root": compute.host_mount_path(lease),
                  "consumer_shared_root": compute.agent_mount_path(lease)}
    with budgeted_endpoint(host, spec, dict(transport), purpose=purpose, **shared) as endpoint:
        yield DriverEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, spec.timeout_s,
                             scope_id=endpoint.scope_id, operation=endpoint.operation,
                             transport=endpoint.delivery, bridge_root=endpoint.bridge_root)


class TaskSets:
    """The pinned task set of every split this evaluator answers for.

    A run scores its attempts on one split and its final arms on another, so an
    evaluator binds more than one task set and each round says which it is
    scoring. Every task of every split is in the protocol the fingerprint
    covers, so a configuration cannot quietly move either set.
    """

    def __init__(self, profiles: Mapping[str, Mapping[str, object]], *, gate: str):
        if not profiles:
            raise ValueError("an OSWorld evaluator binds at least one task set")
        if gate not in profiles:
            raise ValueError("the OSWorld split a run scores its attempts on must be one of its profiles")
        # Keyed by split; a profile loaded by name carries that name as its id.
        self.profiles = {split: {**dict(profile), "id": profile.get("id", split)}
                         for split, profile in profiles.items()}
        self.gate = gate
        self.tasks: dict[str, tuple[TaskSpec, ...]] = {}
        self.manifests: dict[str, Mapping[str, object]] = {}

    @classmethod
    def load(cls, profile_names: Sequence[str], *, gate: str) -> "TaskSets":
        """The task sets of these registered profiles, each keyed by its own id."""
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("OSWorld task_profiles must name at least one profile, each once")
        return cls({name: load_task_profile(name) for name in names}, gate=gate)

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.profiles)

    def upstream_commit(self) -> str:
        commits = {profile["upstream_git_commit"] for profile in self.profiles.values()}
        if len(commits) != 1:
            raise ValueError("OSWorld task profiles pin different upstream revisions")
        return commits.pop()

    def parse(self, source_root: Path) -> None:
        """Verify every task of every split against the configured source."""
        seen: dict[tuple[str, str], str] = {}
        for split, profile in self.profiles.items():
            tasks = tuple(parse_task(source_root, entry) for entry in profile["selection"])
            for task in tasks:
                key = (task.category, task.task_id)
                if key in seen and seen[key] != split:
                    raise ValueError("OSWorld splits " + seen[key] + " and " + split
                                     + " share a task: an attempt split and a held-out split must be disjoint")
                seen[key] = split
            self.tasks[split] = tasks
            self.manifests[split] = task_input_manifest(tasks)

    def of(self, split: str) -> tuple[TaskSpec, ...]:
        if split not in self.tasks:
            raise ValueError("this OSWorld evaluator binds no task set for split " + repr(split))
        return self.tasks[split]

    def manifest(self, split: str) -> Mapping[str, object]:
        if split not in self.manifests:
            raise ValueError("this OSWorld evaluator binds no task set for split " + repr(split))
        return self.manifests[split]

    def assert_unchanged(self, source_root: Path, split: str) -> None:
        tasks = self.of(split)
        if task_input_manifest(tasks) != self.manifest(split):
            raise ValueError("OSWorld task input manifest differs from evaluator preparation")
        for task in tasks:
            if parse_task(source_root, {"category": task.category, "task_id": task.task_id,
                                        "task_path": task.task_path, "sha256": task.sha256}) != task:
                raise ValueError("OSWorld task source changed after evaluator preparation")

    def protocol(self) -> dict[str, object]:
        return {"gate": self.gate,
                "profiles": {split: {key: profile[key] for key in ("id", "sha256", "upstream_git_commit")}
                             for split, profile in sorted(self.profiles.items())},
                "input_manifests": {split: self.manifests[split] for split in sorted(self.manifests)}}

    def freeze_record(self) -> dict[str, object]:
        return {"gate_split": self.gate,
                "task_counts": {split: len(tasks) for split, tasks in sorted(self.tasks.items())}}


__all__ = ["ADAPTER_TARGET", "BASE_NAME_SUFFIX", "POLL_S", "ServeSettings", "TARGET_KEY_ENV",
           "TARGET_KEY_SERVER_ENV", "TaskSets", "authorized", "refuses_anonymous",
           "WEIGHTS_TARGET", "endpoint_serves", "proxy_bypass", "serve_argv", "served_target",
           "session_endpoint", "weights_form"]
