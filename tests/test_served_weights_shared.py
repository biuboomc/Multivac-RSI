"""Serving a weights candidate is one implementation, bound per evaluation.

A candidate that is weights exists only after training, so the evaluation that
scores it has to take a card and serve it. That was the OSWorld package's
``adapters/target_serving.py``; WildClawBench needs the same thing, and a
second copy of it would be two things to keep in step -- two readiness loops,
two places where a server could end up unauthenticated.

So it moved to ``multivac_rsi_evals_harness_support.served_weights`` and the
packages bind it: the subject their refusals name, the two paths inside the
lease, the Host-side variable holding the key, the journal event, and the lease
and key prefixes are :class:`ServeSettings` fields with per-package defaults.

These tests hold the two things that make the move real rather than cosmetic:
there is one implementation (the package re-exports it, it does not re-define
it), and a second subject gets its own names everywhere a name is written --
nothing OSWorld-shaped leaks into a round another evaluation serves. The third
holds what the move must not quietly do: the digest of the moved code is still
inside the evaluator fingerprint, so a receipt is bound to the serving code it
was measured under.
"""
import ast
import importlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import multivac_rsi  # noqa: F401  -- puts plugins/*/src on sys.path
from multivac_rsi_evals_harness_support import served_weights

CONTEXT = 4096


def _package(name):
    return importlib.import_module("examples.task_packages.osworld_harness.adapters." + name)


target_serving = _package("target_serving")


# ------------------------------------------------------- one implementation
def test_the_package_re_exports_the_serving_round_rather_than_defining_one():
    """``served_target`` is the shared function, not a copy that drifted from it."""
    assert target_serving.served_target is served_weights.served_target
    assert target_serving.serve_argv is served_weights.serve_argv
    assert target_serving.endpoint_serves is served_weights.endpoint_serves
    assert issubclass(target_serving.ServeSettings, served_weights.ServeSettings)


def test_the_package_module_carries_no_second_copy_of_the_serving_code():
    """Read off the syntax tree, so a re-added copy fails here and not in review."""
    tree = ast.parse(Path(target_serving.__file__).read_text(encoding="utf-8"))
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    # What the package still owns: its own task sets, its runner's endpoint type,
    # and the two thin wrappers that name the subject.
    assert defined == {"ServeSettings", "TaskSets", "chat_template_defaults", "session_endpoint",
                       "weights_form"}, defined
    body = Path(target_serving.__file__).read_text(encoding="utf-8")
    for moved in ("def served_target(", "def serve_argv(", "def endpoint_serves(",
                  "def refuses_anonymous(", "def proxy_bypass("):
        assert moved not in body, moved


def test_the_packages_defaults_are_the_names_its_messages_and_journal_had():
    settings = target_serving.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64,
                                            context=CONTEXT, served_model="osworld-target")
    assert settings.subject == "OSWorld"
    assert settings.key_env == "RSI_OSWORLD_TARGET_API_KEY"
    assert settings.weights_target == "/job/osworld_target_weights"
    assert settings.adapter_target == "/job/osworld_target_adapter"
    assert settings.journal_event == "osworld_target_served"
    assert settings.label_prefix == "osworld-target-"
    assert settings.key_prefix == "osw-"
    with pytest.raises(ValueError, match="OSWorld serve context must be a positive integer"):
        target_serving.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64, context=0,
                                     served_model="osworld-target")


# ------------------------------------------------- a second subject, end to end
@dataclass(frozen=True)
class OtherSettings(served_weights.ServeSettings):
    """A second evaluation's binding, shaped the way a package writes one."""

    subject: str = "WildClaw"
    key_env: str = "RSI_OTHER_TARGET_API_KEY"
    weights_target: str = "/job/other_target_weights"
    adapter_target: str = "/job/other_target_adapter"
    journal_event: str = "other_target_served"
    label_prefix: str = "other-target-"
    key_prefix: str = "oth-"


class Compute:
    """Enough compute for one serving round: what was put where, and the release."""

    def __init__(self):
        self.puts = []
        self.released = []

    def connect_exec(self, lease, argv, timeout_s=None):
        if argv[:2] == ["python3", "-c"] and "socket" in argv[2]:
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="10.0.0.9\n")
        return SimpleNamespace(exit_code=0, timed_out=False, stdout=json.dumps({"ok": True}))

    def put(self, lease, source, target):
        self.puts.append(str(target))

    def wait(self, lease, state, timeout_s):
        """``wait_compute_ready`` asks for READY."""
        return "READY"

    def release(self, lease):
        self.released.append(lease)


class Host:
    """Enough Host to run one serving round without a card."""

    def __init__(self):
        self.compute = Compute()
        self.launched = []
        self.journal = []
        self.deploy_labels = []

    def host_compute(self):
        return self.compute

    def request_deploy(self, generation, **options):
        self.deploy_labels.append(generation)
        return "lease-9"

    def launch_model_service(self, lease, *, weight_dir, public_host, argv, port, environment=None):
        self.launched.append({"weight_dir": weight_dir, "argv": list(argv),
                              "environment": dict(environment or {}), "port": port})
        return "http://%s:%d" % (public_host, port)

    def serve_process_alive(self, lease, *, port):
        return True

    def trajectory_journal(self):
        return SimpleNamespace(append=lambda event, **fields: self.journal.append((event, fields)))


def _full_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return path


def _answering_opener(payload):
    class Opener:
        def open(self, request, timeout=None):
            if request.get_header("Authorization") is None:
                raise urllib.error.HTTPError(request.full_url, 401, "no", None, None)
            import io

            return io.BytesIO(json.dumps(payload).encode("utf-8"))

    return Opener()


def test_a_second_subject_serves_under_its_own_names_and_nothing_osworld_leaks(tmp_path, monkeypatch):
    host = Host()
    payload = {"data": [{"id": "other-target", "max_model_len": CONTEXT}]}
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **k: _answering_opener(payload))
    monkeypatch.delenv("RSI_OTHER_TARGET_API_KEY", raising=False)
    monkeypatch.delenv("RSI_OSWORLD_TARGET_API_KEY", raising=False)
    settings = OtherSettings(image="registry.example/vllm@sha256:" + "b" * 64, context=CONTEXT,
                             served_model="other-target")

    import os

    with served_weights.served_target(host, settings, _full_checkpoint(tmp_path / "base")) as (url, facts):
        assert url == "http://10.0.0.9:8000/v1"
        # The weights land on this subject's path, and the server is started from it.
        assert "/job/other_target_weights" in host.compute.puts
        assert host.launched[0]["weight_dir"] == "/job/other_target_weights"
        assert not any(target.startswith("/job/osworld_") for target in host.compute.puts)
        # The key lives in this subject's variable, with this subject's prefix.
        key = host.launched[0]["environment"][served_weights.TARGET_KEY_SERVER_ENV]
        assert key.startswith("oth-") and os.environ["RSI_OTHER_TARGET_API_KEY"] == key
        assert "RSI_OSWORLD_TARGET_API_KEY" not in os.environ
        assert facts["api_key_env"] == "RSI_OTHER_TARGET_API_KEY"
        # And the lease label and the journal event are this subject's too.
        assert host.deploy_labels[0].startswith("other-target-")
        assert [event for event, _ in host.journal] == ["other_target_served"]
    assert host.compute.released == ["lease-9"], "the card outlived the round"
    assert "RSI_OTHER_TARGET_API_KEY" not in os.environ, "the key outlived the lease"


def test_a_second_subjects_refusal_names_that_subject():
    with pytest.raises(ValueError, match="WildClaw serve context must be a positive integer"):
        OtherSettings(image="registry.example/vllm@sha256:" + "b" * 64, context=0,
                      served_model="other-target")
    with pytest.raises(ValueError, match="serving a WildClaw target needs at least one GPU"):
        OtherSettings(image="registry.example/vllm@sha256:" + "b" * 64, context=CONTEXT,
                      served_model="other-target", gpu=0)


# ------------------------------------- the moved digest is still in the identity
@pytest.mark.parametrize("module_name", ["evaluation", "weights_evaluation"])
def test_the_evaluator_fingerprint_still_covers_the_moved_serving_code(module_name, monkeypatch):
    """Moving code may not move it out of what a receipt is bound to."""
    module = _package(module_name)
    hashed = []
    original = module._sha256

    def record(path):
        hashed.append(Path(path).resolve())
        return original(path)

    monkeypatch.setattr(module, "_sha256", record)
    module.evaluator_fingerprint({"anything": 1})
    assert Path(served_weights.__file__).resolve() in hashed, [str(path) for path in hashed]
