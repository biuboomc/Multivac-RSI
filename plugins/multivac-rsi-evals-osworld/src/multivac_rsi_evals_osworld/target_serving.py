"""The OSWorld target: how it is served, and which task sets a run scores."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

# ``import multivac_rsi`` is what puts this checkout's plugins/*/src on
# sys.path (multivac_rsi.plugin_trees), so it comes before the plugin import
# below rather than after it.
import multivac_rsi  # noqa: F401

from multivac_rsi_evals_harness_support.agentic_eval_base import served_session_driver
from multivac_rsi_evals_harness_support.paired_scoring import TaskSetSplits
from multivac_rsi_evals_harness_support.served_weights import (
    BASE_NAME_SUFFIX,
    CHAT_TEMPLATE_KWARGS_ARG,
    POLL_S,
    TARGET_KEY_SERVER_ENV,
    TRITON_CACHE_MANAGER,
    TRITON_COMPAT_DIR,
    TRITON_COMPAT_TARGET,
    authorized,
    chat_template_defaults as _chat_template_defaults,
    endpoint_serves,
    multivac_rsi_file,
    proxy_bypass,
    refuses_anonymous,
    serve_argv,
    served_models,
    served_target,
    weights_form as _weights_form,
    _TRITON_COMPAT,
)
from multivac_rsi_evals_harness_support.served_weights import (
    ServeSettings as _ServeSettings,
)

from .runner import TaskSpec, load_task_profile, parse_task, task_input_manifest, validate_task_profile_name

SUBJECT = "OSWorld"
TARGET_KEY_ENV = "RSI_OSWORLD_TARGET_API_KEY"
WEIGHTS_TARGET = "/job/osworld_target_weights"
ADAPTER_TARGET = "/job/osworld_target_adapter"


@dataclass(frozen=True)
class ServeSettings(_ServeSettings):
    """What it takes to serve one OSWorld target on one lease of its own."""

    subject: str = SUBJECT
    key_env: str = TARGET_KEY_ENV
    weights_target: str = WEIGHTS_TARGET
    adapter_target: str = ADAPTER_TARGET
    journal_event: str = "osworld_target_served"
    label_prefix: str = "osworld-target-"
    key_prefix: str = "osw-"


def chat_template_defaults(server_args):
    """What ``--default-chat-template-kwargs`` says, or ``None`` when it is absent."""
    return _chat_template_defaults(server_args, subject=SUBJECT)


def weights_form(path: Path) -> tuple[str, int | None]:
    """``("adapter", rank)`` or ``("full", None)``, named as OSWorld names them."""
    return _weights_form(Path(path), subject=SUBJECT)


@contextmanager
def session_endpoint(host, driver: Mapping[str, object], transport: Mapping[str, object], *,
                     base_url: str | None = None, model: str | None = None,
                     purpose: str, compute=None, lease=None):
    """One scoped DriverEndpoint for a round, pointing at ``base_url`` when served."""
    from .runner import DriverEndpoint

    overrides = dict(driver)
    resolved_model = str(model if model is not None else overrides["model"])
    resolved_base_url = base_url if base_url is not None else overrides.get("base_url")
    key_env = TARGET_KEY_ENV if base_url is not None else str(overrides["api_key_env"])
    timeout_s = float(overrides["timeout_s"])

    def _wrap(endpoint):
        return DriverEndpoint(
            endpoint.base_url, endpoint.api_key, endpoint.model, timeout_s,
            scope_id=endpoint.scope_id, operation=endpoint.operation,
            transport=endpoint.delivery, bridge_root=endpoint.bridge_root,
        )

    with served_session_driver(
        host, overrides, transport,
        base_url=resolved_base_url, model=resolved_model, api_key_env=key_env,
        purpose=purpose, compute=compute, lease=lease, endpoint_factory=_wrap,
    ) as (endpoint, _judge):
        yield endpoint


class TaskSets(TaskSetSplits):
    """The pinned task set of every split this OSWorld evaluator answers for."""

    SUBJECT = SUBJECT
    PROTOCOL_PROFILE_KEYS = ("id", "sha256", "upstream_git_commit")

    @classmethod
    def validate_names(cls, profile_names: Sequence[str], *, gate: str) -> tuple[str, ...]:
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{cls.SUBJECT} task_profiles must name at least one profile, each once")
        for name in names:
            validate_task_profile_name(name)
        if gate not in names:
            raise ValueError(f"the {cls.SUBJECT} split a run scores its attempts on must be one of its profiles")
        if cls.REQUIRE_HELD_OUT and set(names) == {gate}:
            raise ValueError(
                f"a {cls.SUBJECT} weights evaluator binds a held-out split besides the gate "
                "split its attempts are scored on: with the gate split alone nothing "
                "is registered with the run's training guard"
            )
        return tuple(names)

    @classmethod
    def load(cls, profile_names: Sequence[str], *, gate: str, package_root: str | Path) -> "TaskSets":
        root = Path(package_root)
        return cls.load_with(profile_names, gate=gate, loader=lambda name: load_task_profile(name, package_root=root))

    def parse(self, source_root: Path) -> None:
        self.parse_splits(
            source_root,
            parse_split_fn=lambda root, _split, prof: [parse_task(root, entry) for entry in prof["selection"]],
            task_key_fn=lambda task: (task.category, task.task_id),
            manifest_fn=task_input_manifest,
        )

    def assert_unchanged(self, source_root: Path, split: str) -> None:
        self.assert_manifest_unchanged(split, manifest_fn=task_input_manifest)
        for task in self.of(split):
            if parse_task(source_root, {"category": task.category, "task_id": task.task_id,
                                        "task_path": task.task_path, "sha256": task.sha256}) != task:
                raise ValueError("OSWorld task source changed after evaluator preparation")


__all__ = ["ADAPTER_TARGET", "BASE_NAME_SUFFIX", "CHAT_TEMPLATE_KWARGS_ARG", "POLL_S",
           "SUBJECT", "ServeSettings", "TARGET_KEY_ENV",
           "TARGET_KEY_SERVER_ENV", "TRITON_CACHE_MANAGER", "TRITON_COMPAT_DIR",
           "TRITON_COMPAT_TARGET", "TaskSets", "authorized", "chat_template_defaults",
           "multivac_rsi_file", "refuses_anonymous",
           "WEIGHTS_TARGET", "endpoint_serves", "proxy_bypass", "serve_argv", "served_models",
           "served_target", "session_endpoint", "weights_form"]
