"""Serving a weights candidate on a lease of its own, for any evaluation.

A candidate that is weights exists only after training, so no configuration can
name it and the evaluation that scores it has to serve it itself: take a card,
put the weights there, start the serving library, prove the endpoint lists what
was asked for, and release the card whatever happens -- which is what keeps a
lease from outliving the round that asked for it.

That is the same job whatever the benchmark is, and this module is the one
implementation of it. It was the OSWorld package's
``adapters/target_serving.py`` first and is moved here, unchanged except that
what belongs to one evaluation rather than to serving is now read off
:class:`ServeSettings`: the subject its refusals name, the two paths the
weights and an adapter land on inside the lease, the Host-side variable holding
the key of the target served right now, the journal event a served round
appends, and the prefixes of the lease label and of the generated key. A
package keeps its own names by subclassing :class:`ServeSettings` and giving
those fields its own defaults, so its messages and its journal read exactly as
before.

``rsibench_gpqa_weights`` is the precedent for leasing and serving a model
inside an evaluation; the readiness and model-listing checks here are
:class:`multivac_rsi_serving_builtin.vllm.ManagedVllmService`'s, including the
one fact that cost ``v02lora-chain-20261117a`` a whole readiness window -- a
LoRA card may report ``max_model_len: null``, which states no bound of its own
rather than a different one.

What is deliberately *not* here: binding the task sets a run scores (each
benchmark's profiles have their own shape), and the metered endpoint a unit
reaches (each package's runner has its own endpoint type). Both stay in the
package that owns them.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import re
import os
from pathlib import Path
import secrets as secret_tokens
import time
from typing import Mapping
import urllib.error
import urllib.request
import uuid

from multivac_rsi.failure_text import declare_secret_names

#: What an evaluation that did not name itself is called in a refusal.
DEFAULT_SUBJECT = "the evaluation"

#: vLLM lists one card per served name, so a served adapter's base needs its own.
BASE_NAME_SUFFIX = "-base"

#: Health-poll cadence while the server loads tens of gigabytes of weights.
POLL_S = 5.0

#: The variable vLLM reads its ``--api-key`` from, so the key can travel in the
#: launch environment instead of in the server's arguments.
TARGET_KEY_SERVER_ENV = "VLLM_API_KEY"

_GPU_PROBE = ("import json,torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
              "free,total=torch.cuda.mem_get_info(); "
              "print(json.dumps({'free_bytes':free,'total_bytes':total,'devices':torch.cuda.device_count()}))")
_ADDRESS_PROBE = "import socket;print(socket.gethostbyname(socket.gethostname()))"


def multivac_rsi_file() -> str:
    """Where multivac_rsi is on the Host, for the files a lease needs shipped."""
    import multivac_rsi

    return multivac_rsi.__file__


#: The vLLM flag that sets the chat template's defaults for every request.
CHAT_TEMPLATE_KWARGS_ARG = "--default-chat-template-kwargs"


def chat_template_defaults(server_args, *, subject: str = DEFAULT_SUBJECT):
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
            raise ValueError(subject + " serve " + CHAT_TEMPLATE_KWARGS_ARG + " has no value")
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        raise ValueError(subject + " serve " + CHAT_TEMPLATE_KWARGS_ARG
                         + " must be a JSON object") from error
    if not isinstance(parsed, dict):
        raise ValueError(subject + " serve " + CHAT_TEMPLATE_KWARGS_ARG + " must be a JSON object")
    return parsed


@dataclass(frozen=True)
class ServeSettings:
    """What it takes to serve one evaluation target on one lease of its own."""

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
    #: A harness that reads one action per reply refuses every step of a
    #: target that emits a reasoning trace, and the round then scores near
    #: zero for a reason that has nothing to do with the weights. But a model
    #: card may have thinking on by default and report its published number
    #: without stating the setting behind it, so which of the two a run
    #: measures is a question about the model and not a safety rail: it is
    #: declared here, the flag is generated from it, and both answers are
    #: expressible.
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
    #: What this evaluation is called in the refusals this module raises.
    subject: str = DEFAULT_SUBJECT
    #: The Host-side variable holding the key of the target served right now.
    #:
    #: vLLM binds every interface and the URL handed to the proxy is the
    #: lease's cluster-routable address, because the two consumers -- this
    #: controller's readiness poll and the Host-owned metered proxy -- run on
    #: the control host while the server runs on a GPU worker. Loopback is
    #: therefore not available, and until this variable existed the server
    #: answered anyone on the cluster who could reach that address.
    #:
    #: The key is generated per round, lives only in this process's
    #: environment (declared a secret, so the platform redacts it from
    #: recorded text by value), and is removed when the lease is released. It
    #: never enters a command line, never reaches a configuration and never
    #: reaches the unit -- the unit is given the proxy's own key.
    key_env: str = "RSI_SERVED_TARGET_API_KEY"
    #: Where the weights and an adapter are put inside the serving lease.
    weights_target: str = "/job/served_target_weights"
    adapter_target: str = "/job/served_target_adapter"
    #: The trajectory-journal event a served round appends.
    journal_event: str = "served_target"
    #: What a lease taken for a round is labelled, before its own suffix.
    label_prefix: str = "served-target-"
    #: What the generated key starts with, so a leaked one is recognisable.
    key_prefix: str = "srv-"

    def __post_init__(self) -> None:
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi_serving_builtin.vllm import RESERVED_SERVER_ARGS, RESERVED_WITH_ADAPTER

        object.__setattr__(self, "image", assert_image_digest_pinned(self.image))
        if not isinstance(self.served_model, str) or not self.served_model.strip():
            raise ValueError("a served " + self.subject + " target needs the model name its requests carry")
        for name in ("context", "port", "cpu", "mem_gb", "ready_timeout_s", "queue_timeout_s",
                     "execution_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) is not int or value <= 0:
                raise ValueError(self.subject + " serve " + name + " must be a positive integer")
        if type(self.gpu) is not int or self.gpu < 1:
            raise ValueError("serving a " + self.subject + " target needs at least one GPU")
        if self.port > 65535:
            raise ValueError("invalid " + self.subject + " serve port")
        reserved = set(RESERVED_SERVER_ARGS) | set(RESERVED_WITH_ADAPTER)
        values = tuple(str(value) for value in self.server_args)
        # ``--host`` is already in the platform's RESERVED_SERVER_ARGS, so the
        # bind address cannot be moved from a configuration. ``--api-key`` is
        # not, and it is the one flag that would put a secret in argv.
        if any(value.split("=", 1)[0] in reserved | {"--api-key", CHAT_TEMPLATE_KWARGS_ARG}
               for value in values):
            raise ValueError(self.subject + " serve server_args cannot move the weights, the served name, "
                             "the context bound, the address, the adapter flags, the API key or "
                             "the chat template defaults")
        if self.thinking is not None and type(self.thinking) is not bool:
            raise ValueError(self.subject + " serve thinking must be true, false or null")
        object.__setattr__(self, "server_args", values)
        environment = dict(self.environment)
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in environment.items()):
            raise ValueError(self.subject + " serve environment must be strings")
        if TARGET_KEY_SERVER_ENV in environment:
            # It would travel in ``environment_argv``, which is argv: the
            # gateway records every command line in the session ledger
            # unredacted. The plugin passes the key through the launch
            # environment instead, and generates it itself.
            raise ValueError("a served " + self.subject + " target's " + TARGET_KEY_SERVER_ENV + " is the "
                             "plugin's to set, and it may not travel in a command line")
        for owned in ("TRITON_CACHE_MANAGER", "PYTHONPATH"):
            if owned in environment:
                # Naming the multivac-rsi-qualified cache manager here is what made
                # vLLM exit during startup: a serving image has no multivac_rsi. The
                # plugin ships the module as a file and names it itself.
                raise ValueError("a served " + self.subject + " target's " + owned + " is the plugin's to set, "
                                 "because the module it names travels into the lease as a file")
        object.__setattr__(self, "environment", environment)
        if self.max_lora_rank is not None and (type(self.max_lora_rank) is not int or self.max_lora_rank <= 0):
            raise ValueError(self.subject + " serve max_lora_rank must be a positive integer")
        if type(self.symmetric_lora) is not bool:
            raise ValueError(self.subject + " serve symmetric_lora must be a boolean")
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


def weights_form(path: Path, *, subject: str = DEFAULT_SUBJECT) -> tuple[str, int | None]:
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
        raise ValueError(subject + " target weights are a PEFT adapter directory (adapter_config.json) "
                         "or a full checkpoint (config.json)")
    if not any(path.glob("*.safetensors")):
        raise ValueError(subject + " target checkpoint lacks model safetensors")
    return "full", None


#: An interpreter a serving image states: an absolute path, nothing to resolve.
_INTERPRETER = re.compile(r"/[A-Za-z0-9_./+-]+")


def serving_interpreter(value, subject: str) -> str:
    """The interpreter that starts a weights server, as the serving image states it.

    ``multivac_rsi_serving_builtin.vllm.build_vllm_serve_argv`` writes a bare ``python``, and a
    vLLM serving image has none on its PATH: the server exits at once with
    "env: 'python': No such file or directory" (pkasmoke07-20261129a's pristine
    reference, three times). Which interpreter runs is the image's to state, so
    every weights serve path asks for it here and a bare name is refused.
    """
    if not isinstance(value, str) or not _INTERPRETER.fullmatch(value):
        raise ValueError(subject + " must be the serving image's absolute interpreter path (for example "
                         "/usr/bin/python3.12): a bare python is not on a vLLM image's PATH")
    return value


def vllm_serve_command(python, weights, **options) -> list[str]:
    """``build_vllm_serve_argv`` run by the image's own interpreter: the one place both serve paths ask."""
    from multivac_rsi_serving_builtin.vllm import build_vllm_serve_argv
    interpreter = serving_interpreter(python, "the serving interpreter")
    return [interpreter, *build_vllm_serve_argv(weights, **options)[1:]]


def serve_argv(settings: ServeSettings, *, weights: str, adapter: str | None,
               rank: int | None, environment: Mapping[str, str]) -> list[str]:
    """The serving command for these weights: alone, or with an adapter over them."""
    from multivac_rsi.driver_services.contract import environment_argv
    from multivac_rsi_serving_builtin.vllm import lora_rank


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
        argv = vllm_serve_command(settings.python, weights, port=settings.port, module=settings.module,
                                  extra=extra)
    else:
        argv = vllm_serve_command(
            settings.python, weights, port=settings.port, module=settings.module, extra=extra,
            adapter=adapter, adapter_name=name,
            max_lora_rank=lora_rank(rank if settings.max_lora_rank is None else settings.max_lora_rank))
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
            raise ValueError("a " + settings.subject + " target's adapter must be a PEFT adapter directory")
        if form != "full":
            raise ValueError("an adapter is served over a full base checkpoint")
    if rank is not None:
        # vLLM allocates LoRA slots from a fixed set of ranks. Asking it for a
        # rank outside that set fails after the card is held and the base
        # checkpoint is copied in, so the rank is checked before the lease.
        from multivac_rsi_serving_builtin.vllm import lora_rank

        lora_rank(rank if settings.max_lora_rank is None else settings.max_lora_rank)
        if settings.max_lora_rank is not None and rank > settings.max_lora_rank:
            # The slot size is the configured one, and vLLM refuses an adapter
            # wider than it -- after the card is held and the base checkpoint
            # is in place. A legal rank is not the same as a rank this server
            # has room for, and only this comparison catches the difference.
            raise ValueError("a " + settings.subject + " adapter of rank " + str(rank) + " cannot be served under "
                             "serve.max_lora_rank " + str(settings.max_lora_rank)
                             + ": raise the configured rank or train a narrower adapter")
    generation = label or (settings.label_prefix + uuid.uuid4().hex[:10])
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
            raise RuntimeError("the " + settings.subject + " serving lease failed its GPU runtime check")
        compute.put(lease, _TRITON_COMPAT, TRITON_COMPAT_TARGET)
        compute.put(lease, Path(weights), settings.weights_target)
        served_adapter = None
        if adapter is not None:
            compute.put(lease, Path(adapter), settings.adapter_target)
            served_adapter = settings.adapter_target
        address = compute.connect_exec(lease, ["python3", "-c", _ADDRESS_PROBE], timeout_s=60)
        if address.exit_code or address.timed_out:
            raise RuntimeError("cannot observe the " + settings.subject + " serving lease address")
        public = address.stdout.strip()
        argv = serve_argv(settings, weights=settings.weights_target, adapter=served_adapter, rank=rank,
                          environment=settings.environment)
        # Generated here, so no configuration, site profile or artifact holds
        # it; declared, so the platform redacts it from recorded text by value.
        key = settings.key_prefix + secret_tokens.token_urlsafe(32)
        declare_secret_names([settings.key_env])
        os.environ[settings.key_env] = key
        url = host.launch_model_service(lease, weight_dir=settings.weights_target, public_host=public,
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
                    try:
                        alive = host.serve_process_alive(lease, port=settings.port)
                    except (OSError, RuntimeError, ValueError):
                        # An unavailable process-state observation is not verified exit.
                        alive = None
                    if alive is False:
                        raise RuntimeError("the " + settings.subject + " target server exited during startup")
                    if time.monotonic() >= deadline:
                        if mismatch is not None:
                            raise RuntimeError(
                                "the " + settings.subject + " target server answered but never listed the target "
                                "this evaluation asked for: it wanted " + settings.served_model
                                + (" over " + settings.served_model + BASE_NAME_SUFFIX
                                   if served_adapter is not None else "")
                                + " at max_model_len " + str(settings.context)
                                + ", and the server listed " + repr(mismatch))
                        raise TimeoutError("the " + settings.subject + " target server did not become ready")
                    time.sleep(POLL_S)
            if not refuses_anonymous(opener, url + "/models"):
                # It is bound to every interface at a routable address, so an
                # unauthenticated server is open to the cluster. Refusing here
                # costs the round; serving anyway costs the cards.
                raise RuntimeError("the " + settings.subject + " target server answered a request carrying no key; "
                                   "it is reachable from the cluster and must not be used")
            facts = {"form": "adapter_over_base" if served_adapter else form, "adapter_rank": rank,
                     "lease_id": str(lease), "served_model": settings.served_model, "gpu": settings.gpu,
                     # A name, never the value; it says the target was authenticated.
                     "api_key_env": settings.key_env}
            host.trajectory_journal().append(settings.journal_event, **{**facts,
                                                                         **dict(journal_fields or {})})
            yield url, facts
    finally:
        # The key dies with the lease it authenticated.
        os.environ.pop(settings.key_env, None)
        compute.release(lease)
