"""Placeholders must be finite.

A unit the platform leases runs nothing of its own; a placeholder keeps it
alive between commands. That placeholder must end by itself: it is bounded by
the lease's own lifetime and, optionally, by ``placeholder_max_s``
(multivac_rsi.compute.placeholder). With nothing finite to bound it, it is refused.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendState
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, LeaseState, Role
from multivac_rsi.compute.placeholder import LIFETIME_MARGIN_S, PlaceholderBound
from multivac_rsi.host import Host
from multivac_rsi_evals_harbor.sandboxes.brainbox import environment_spec
from multivac_rsi.site_profile import OPTIONAL_SITE_FIELDS, backend_site_options

ROOT = Path(__file__).resolve().parents[1]

#: What a never-ending placeholder looks like in source: ``sleep inf`` /
#: ``sleep infinity`` in a command line, the argv form ``("sleep", "inf")``,
#: a bare ``"infinity"`` argument after a sleep entrypoint, and the other
#: common never-ending idle, ``tail -f /dev/null``.
UNBOUNDED = re.compile(
    r"sleep\s+inf(inity)?\b"
    r"|[\"']sleep[\"']\s*,\s*[\"']inf(inity)?[\"']"
    r"|[\"']infinity[\"']"
    r"|tail\s+-f\s+/dev/null")


def _non_test_sources():
    for top in ("src", "scripts", "docker"):
        for path in sorted((ROOT / top).rglob("*")):
            if not path.is_file() or "tests" in path.relative_to(ROOT).parts[:-1]:
                continue
            if path.name.startswith("test_") or path.suffix in {".whl", ".pyc", ".png", ".gz", ".zip"}:
                continue
            try:
                yield path, path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue


def test_no_non_test_source_starts_a_placeholder_that_never_ends():
    found = [f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}: {match.group(0)}"
             for path, text in _non_test_sources() for match in UNBOUNDED.finditer(text)]
    assert not found, "placeholders must be finite:\n" + "\n".join(found)


@pytest.mark.parametrize("sample", ['bash -lc "sleep infinity"', "sleep inf", '("sleep", "inf")',
                                    "['sleep', 'infinity']", 'argv.extend([image, "infinity"])',
                                    "tail -f /dev/null"])
def test_the_guard_recognises_each_never_ending_form(sample):
    assert UNBOUNDED.search(sample)


@pytest.mark.parametrize("sample", ['float("inf")', "sleep 3600", "exec sleep 660", "time.sleep(5)"])
def test_the_guard_leaves_finite_and_unrelated_forms_alone(sample):
    assert not UNBOUNDED.search(sample)


# --------------------------------------------------------------- the bound
def test_the_lease_lifetime_bounds_the_sleep():
    assert PlaceholderBound.from_options().seconds(3600) == 3600 + LIFETIME_MARGIN_S


def test_the_optional_cap_lowers_it_and_never_raises_it():
    assert PlaceholderBound.from_options(1800).seconds(7200) == 1800
    assert PlaceholderBound.from_options(10 ** 6).seconds(60) == 60 + LIFETIME_MARGIN_S


def test_without_a_lifetime_the_cap_alone_bounds_it():
    assert PlaceholderBound.from_options(900).seconds() == 900


def test_with_nothing_finite_the_placeholder_is_refused():
    with pytest.raises(ValueError, match="finite"):
        PlaceholderBound.from_options().seconds()
    with pytest.raises(ValueError, match="finite"):
        PlaceholderBound.from_options().seconds(float("inf"))


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3600", True])
def test_a_cap_must_be_whole_positive_seconds(bad):
    with pytest.raises(ValueError):
        PlaceholderBound.from_options(bad)


def test_the_shell_form_execs_a_finite_sleep():
    assert PlaceholderBound.from_options().shell(60, marker="OK") == f"echo OK; exec sleep {60 + LIFETIME_MARGIN_S}"


def test_the_cap_is_a_site_profile_field_mapped_to_the_backend_option():
    assert OPTIONAL_SITE_FIELDS["placeholder_max_s"] == "placeholder_max_s"
    site = {"rjob_charged_group": "g", "rjob_image": "i", "rjob_ssh_gateway": "s", "rjob_ssh_namespace": "n",
            "rjob_ssh_cluster_user": "u", "rjob_gpfs_host_base": "/h", "rjob_gpfs_uri_base": "gpfs://x",
            "placeholder_max_s": 3600}
    assert backend_site_options("rjob", site)["placeholder_max_s"] == 3600


def test_a_brainbox_template_sleeps_no_longer_than_its_lifecycle():
    image = "registry.example/img@sha256:" + "a" * 64
    assert environment_spec(image, cpu="1", memory="1Gi", lifecycle_minutes=30)["entrypoint"] == \
        ["sleep", str(30 * 60 + LIFETIME_MARGIN_S)]
    assert environment_spec(image, cpu="1", memory="1Gi", lifecycle_minutes=30,
                            placeholder_max_s=1000)["entrypoint"] == ["sleep", "1000"]


# -------------------------------------------------------------------- rjob
@pytest.fixture
def identity(tmp_path: Path) -> Path:
    p = tmp_path / "id_ed25519"
    p.write_text("fake-key\n", encoding="utf-8")
    return p


def _rjob(identity, tmp_path, monkeypatch, **options):
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir(parents=True, exist_ok=True)
    b = RjobRlaunchBackend(**rjob_site(transport=tr, identity_file=identity, ready_timeout_s=5,
                                       poll_interval_s=0.05, rsi_host_root=root, **options))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *a, **k: ExecResult(0, "", "", 0), close=lambda: None))
    return b, tr


def _submit_args(tr):
    return next(c for c in tr.calls if c[1] == "submit")


def _sleep_of(args):
    body = args[args.index("--") + 3]
    assert args[args.index("--") + 1:args.index("--") + 3] == ["bash", "-lc"]
    match = re.fullmatch(r"echo RSI_RJOB_WORKER_OK; exec sleep (\d+)", body)
    assert match, body
    return int(match.group(1))


@pytest.mark.parametrize("timeout_s", [60, 7200])
def test_rjob_submit_carries_a_finite_sleep_bounded_by_the_lease(identity, tmp_path, monkeypatch, timeout_s):
    b, tr = _rjob(identity, tmp_path, monkeypatch)
    h = b.provision(_req(timeout_s=timeout_s))
    args = _submit_args(tr)
    assert _sleep_of(args) == timeout_s + LIFETIME_MARGIN_S
    assert "--auto-restart=false" in args
    assert not UNBOUNDED.search(" ".join(args))
    assert b.capabilities().bounded_placeholder
    b.destroy(h)


@pytest.mark.parametrize("cap,timeout_s", [(1200, 10 ** 6), (5000, 7200)])
def test_rjob_submit_sleep_is_within_a_configured_cap(identity, tmp_path, monkeypatch, cap, timeout_s):
    b, tr = _rjob(identity, tmp_path, monkeypatch, placeholder_max_s=cap)
    h = b.provision(_req(timeout_s=timeout_s))
    seconds = _sleep_of(_submit_args(tr))
    assert 0 < seconds <= cap and seconds == min(cap, timeout_s + LIFETIME_MARGIN_S)
    b.destroy(h)


@pytest.mark.parametrize("value", ["true", "True", "on-failure"])
def test_rjob_refuses_auto_restart(identity, tmp_path, monkeypatch, value):
    with pytest.raises(ValueError, match="auto_restart"):
        _rjob(identity, tmp_path, monkeypatch, auto_restart=value)


def test_a_succeeded_rjob_job_reads_as_exited(identity, tmp_path, monkeypatch):
    b, _ = _rjob(identity, tmp_path, monkeypatch)
    assert b._map_state("SUCCEEDED", None) is BackendState.EXITED


# ----------------------------------------------------------------- gateway
class _PlaceholderBackend(FakeGpuBackend):
    def __init__(self, bounded: bool):
        super().__init__()
        self._bounded = bounded

    def capabilities(self):
        return replace(super().capabilities(), bounded_placeholder=self._bounded)


def _ready_lease(tmp_path, bounded):
    backend = _PlaceholderBackend(bounded)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    client = host.agent_context().compute
    lease = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/test@sha256:" + "a" * 64,
                                     gpu=1, timeout_s=3600))
    client.wait(lease, timeout_s=5)
    live = host.gateway._live[lease]
    backend.units[live.handle].state = BackendState.EXITED
    return host, client, lease


def test_a_placeholder_that_ended_is_an_expired_lease_not_a_failure(tmp_path):
    host, client, lease = _ready_lease(tmp_path, bounded=True)
    try:
        assert client.state(lease) == LeaseState.TIMEOUT
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
        notes = [e for e in host.ledger.of_kind(LedgerKind.NOTE) if "placeholder" in (e.note or "")]
        assert notes and notes[-1].charged is False
        # Ending it again is a no-op, not a second receipt or a restart.
        assert host.gateway.release(lease).final_state == LeaseState.TIMEOUT
    finally:
        host.close()


def test_waiting_for_done_returns_when_the_placeholder_ended(tmp_path):
    host, client, lease = _ready_lease(tmp_path, bounded=True)
    try:
        assert host.gateway.wait(lease, until="DONE", timeout_s=2) == LeaseState.TIMEOUT
    finally:
        host.close()


def test_a_backend_without_a_finite_placeholder_keeps_its_old_meaning(tmp_path):
    host, client, lease = _ready_lease(tmp_path, bounded=False)
    try:
        assert client.state(lease) == LeaseState.READY
    finally:
        host.close()
