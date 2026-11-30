"""Every ring of a pKa two-layer run that has to cover the child's ending does,
and the child's session ends early enough to have one.

``pkasmoke08-20261123zb`` was killed by the ring outside it: the layer's
``limits.timeout_s`` and the lower run's own ``agent.timeout_s`` were both
21600, so ``child_runs._reap`` sent SIGTERM at 02:07:20Z while the child's own
session deadline was 02:07:23.5Z. The child never ran its ``session_time``
handover or its task finalization, so ``result.task_finalization`` and
``held_out`` are null in a run whose files are otherwise complete.

The clause that run needed, and that no guard had, is the last one here: **a
child's session has to end at least one held-out wave before its own wall**,
because what it does after its session ends is the final protocol on the
held-out splits, and that wave is bounded by the split's own deadline rather
than by anything measured.

What this file does NOT assert, and why. ``test_osworld_layer_session_outlasts
_wall`` requires each Agent's *session lease* to outlast its run's wall, which
is right for rows whose session spans the whole wall. These rows end the lower
session 15300 s early on purpose, and the lease cannot be stretched to cover
that: ``run_config.py:265`` reads ``agent.session_grace_s`` but the allowed
field list for ``agent`` (``run_config.py:227``) refuses that key, so the grace
is always ``default_session_grace_s`` -- a tenth of the session, capped at 3600
-- and a margin above 2700 s puts the wall past the lease by construction. It
is not needed either: the final protocol runs in the evaluation's own leases
driven by the controller, not in the Agent's worker. So the rings asserted here
are the ones that do have to cover the ending -- the Driver service's ``ttl_s``,
which keeps the candidate served, and the evaluation's execution window, which
holds its leases -- and the Agent's lease is only asked to cover the session it
hosts.

Scope. The universe is the rows whose assembled lower run is the pKa package,
so a new pKa two-layer row joins this guard without anyone remembering to add
it, and ``PKA_LAYERED_ROWS`` is exact so the clauses cannot pass by reaching
nothing. This is not a repository-wide law: other rows size their clocks on
other principles, which the OSWorld file states for its own.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.agent_cpu import default_session_grace_s
from multivac_rsi.child_runs import ChildLimits
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_evaluations.layer import lower_run_preview
from multivac_rsi_evals_harness_support.dsh_harness_worker import WARM_TIMEOUT_S

from site_examples import site_patch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
#: accept_07, accept_07b, accept_08 and the smoke variant of each.
PKA_LAYERED_ROWS = 6
#: How many requests each of these rows' model services answers at once.
#:
#: The platform default is 1 (``driver_service.max_concurrent_requests``), and
#: at 1 a request that arrives while another is being answered waits with no
#: byte going out, which the harness client ends after 300 s of silence. The
#: request is then dispatched to a socket nobody reads and charged the whole
#: token bound. Measured on ``pkasmoke07-20261126zb`` / ``za``: 76 and 89
#: requests, **zero overlapping pairs**; 20 of zb's ended that way; the deepest
#: run of abandoned requests draining back to back was **5**; the longest a
#: single request held the one slot was **936 s**; and the Agent itself is
#: sequential (never two steps open at once), so it has one live request at a
#: time. 8 covers that measured worst case with margin.
#:
#: It is headroom, not a bound: nothing purges a request whose client has gone,
#: so a long enough run exhausts any value here. The bound is fix-u's u5. And
#: it fixes only one half -- a live request queued behind a slow or abandoned
#: one. A *retry* resends identical bytes and still serializes on the shared
#: ledger ``ref`` however high this is set.
#:
#: It takes effect without a second file: these rows pin no ``--max-num-seqs``,
#: and a vLLM server started without one is not serial.
#:
#: On a row that shares one service between its two layers
#: (:data:`SHARED_DRIVER_ROWS`) this number bounds the **upper** run's own
#: requests only. The lower run is served from above
#: (``managed_driver.attach_served_driver``) and gains no ``service_binding``,
#: so its requests pass through no service guard and nothing in the platform
#: bounds how many it has in flight; the vLLM server itself, started without
#: ``--max-num-seqs``, is what takes them. Measured on the lower run of
#: ``pkasmoke08-20261128b`` (its evaluated sessions and reference included,
#: since they use the same bound transport): 541 Driver requests, at most
#: **3** in flight at once. The upper Agent adds at most one, at a boundary.
SERVICE_CONCURRENCY = 8
PACKAGE = "aisle_pka_estimation_static"
#: The rows whose two layers run on ONE Driver service, held by the upper run
#: (``driver_service.shared_with_lower_layers``): both arms, #7 and #8.
#:
#: ``pkasmoke08-20261128b`` died of two services. The upper one is used only at
#: round boundaries, so it sent no request from 18:47:52Z to 01:39:40Z (6 h
#: 51 m) while the lower run worked; the cluster stops a card-holding pod that
#: serves nothing for about 4 h, its rjob ended ``Stopped`` with no failure,
#: and the first round boundary found "driver deployment is not running". One
#: shared service is kept busy by the lower run's own traffic, and the run holds
#: one card instead of two.
#:
#: The weights arm (#7) shares too, from 2026-11-29. Its lower Agent is served
#: the base for the whole run (one generation, promotion after the final
#: protocol, and ``reload`` has no production caller), so the upper's base
#: service is what it would have served itself. Sharing was first refused,
#: "declared to serve different models, in base_revision": the lower's base
#: carries the revision its self-iteration declares and the upper declared
#: none. The upper now declares the same revision
#: (:data:`SHARED_BASE_REVISION`), pinned against the lower's own declaration.
#: OSWorld #5, a weights arm, already shares the same way.
SHARED_DRIVER_ROWS = frozenset({
    "accept_07_pka_layer2_qwen27b_dsh.json",
    "accept_07b_pka_layer2_all_latest_qwen27b_dsh.json",
    "accept_08_pka_layer2_qwen27b_dsh.json",
    "smoke_07_pka_layer2_qwen27b_dsh.json",
    "smoke_07b_pka_layer2_all_latest_qwen27b_dsh.json",
    "smoke_08_pka_layer2_qwen27b_dsh.json",
})
#: What a child still has to do once its final protocol has returned: choose
#: the submission and write the results. Measured at 41 s on
#: pkasmoke08-20261123zb (SIGTERM 02:07:20Z, lower control/result.json
#: 02:08:01Z); the figure here is one ``stop_grace_s``, the smallest round
#: number above it.
RESULT_WRITE_S = 900.0


def _session_lease_s(agent) -> float:
    """What the worker's lease will ask for, by the producer's own arithmetic."""
    session = int((agent or {}).get("timeout_s", 7200))
    grace = (agent or {}).get("session_grace_s")
    if type(grace) is int and grace > 0:
        return float(session + grace)
    return float(session + default_session_grace_s(session))


def _held_out_wave_s(session) -> float:
    """The longest held-out session this lower run admits.

    One wave is one session per concurrency slot and every slot runs to the
    same deadline, so a wave is as long as its longest session: the deadline
    the lower run declares for the held-out splits.
    """
    per_split = session.get("split_session_timeout_s") or {}
    return float(max([*per_split.values(), session.get("session_timeout_s", 7200)]))


def _finalization_calls(lower_options) -> int:
    """How many evaluation calls this run's ending makes, from its declaration.

    ``configured.py`` runs one ``submit_attempt`` per candidate per repeat
    (``:1924``, the ``range(1, repeats + 1)`` over ``candidates``) and then one
    per candidate per report target (``_report_targets``, ``:2133-2147``), so
    the ending is ``len(candidates) x (repeats + len(report_targets))`` calls
    and not the one wave this clause used to allow. For these rows that is
    2 x (1 + 1) = 4: two candidates, the validation target, and the ``test``
    report target.

    Each call is counted as one wave. That holds while a held-out split has no
    more instances than ``session.concurrency``, which is the case here -- the
    validation split has two and ``test`` has one, measured on a real run,
    since the instances live in the task image and cannot be counted from this
    repository. A split that outgrew the concurrency would need its own
    ``ceil`` here, and this comment is where to add it.
    """
    final = (lower_options.get("final") or {})
    candidates = final.get("candidates") or ["selected"]
    repeats = int(final.get("repeats", 1))
    targets = dict(final.get("report_targets") or {})
    return len(candidates) * (repeats + len(targets))


def _shares_its_driver(raw) -> bool:
    return (raw.get("driver_service") or {}).get("shared_with_lower_layers") is True


def _patches(base_patch):
    if base_patch is None:
        return []
    return list(base_patch) if isinstance(base_patch, list) else [base_patch]


def _serving_options(raw, lower) -> dict:
    """The options of the service that answers the lower Agent.

    With ``driver_service.shared_with_lower_layers`` the lower run holds no
    service of its own and is answered by the upper one, so the lower run's
    own ``driver_service`` -- still present in its base configuration -- is
    inert, and asserting on it would pass or fail on a service that never runs.
    """
    if _shares_its_driver(raw):
        return dict((raw.get("driver_service") or {}).get("options") or {})
    return dict((lower.get("driver_service") or {}).get("options") or {})


def _lower_as_started(raw, settings) -> dict:
    """The lower run as the layer starts it: on a shared row, with the
    overlay ``child_runs`` applies (``run_config.served_driver_overlay``), the
    same fragment the check applies."""
    from multivac_rsi.run_config import served_driver_overlay
    patches = _patches(settings.get("base_patch"))
    if _shares_its_driver(raw):
        patches = patches + served_driver_overlay({"model_source": "served-from-above"})
    return lower_run_preview(settings.get("base_config"), patches)


def _rows():
    found = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        evaluation = ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        if evaluation.get("plugin") != "layer":
            continue
        config = RunConfig.load(path, overlay=site_patch(path))
        options = thaw_json(config.task_setup_options or {})
        settings = (options.get("evaluation") or {}).get("options") or {}
        lower = lower_run_preview(settings.get("base_config"), settings.get("base_patch"))
        if Path(str(lower.get("package") or "")).name != PACKAGE:
            continue
        lower_options = ((lower.get("task_setup") or {}).get("options") or {})
        lower_session = ((lower_options.get("evaluation") or {}).get("options") or {}).get(
            "session") or {}
        found.append({
            "name": path.name,
            "upper_session_lease_s": _session_lease_s(raw.get("agent")),
            "upper_wall_s": float((options.get("overrides") or {})["budget"]["wall_s"]),
            "child_wall_limit_s": float((settings.get("limits") or {}).get(
                "timeout_s", ChildLimits.timeout_s)),
            "lower_session_s": float((lower.get("agent") or {})["timeout_s"]),
            "lower_session_lease_s": _session_lease_s(lower.get("agent")),
            "lower_wall_s": float((lower_options.get("overrides") or {})["budget"]["wall_s"]),
            "shared_driver": _shares_its_driver(raw),
            "lower_base_patch_driver": [
                "driver_service" in patch for patch in _patches(settings.get("base_patch"))],
            "lower_subject": ((lower.get("self_iteration") or {}).get("subject")),
            "lower_base_revision": ((((lower.get("self_iteration") or {}).get("initial") or {})
                                     .get("base") or {}).get("revision")),
            "upper_base_revision": (((raw.get("driver_service") or {}).get("options") or {})
                                    .get("base_revision")),
            "lower_driver_ttl_s": float(_serving_options(raw, lower)["ttl_s"]),
            "upper_gpu_s": float((options.get("overrides") or {})["budget"]["gpu_s"]),
            "child_gpu_s": float((settings.get("budget") or {})["gpu_s"]),
            "evaluation_execution_s": float(lower_session["execution_timeout_s"]),
            "held_out_wave_s": _held_out_wave_s(lower_session),
            "finalization_calls": _finalization_calls(lower_options),
            "upper_service_concurrency": (
                ((raw.get("driver_service") or {}).get("options") or {})
                .get("max_concurrent_requests")),
            "lower_service_concurrency": (
                None if _shares_its_driver(raw) else
                ((lower.get("driver_service") or {}).get("options") or {})
                .get("max_concurrent_requests")),
            "lower_as_started": _lower_as_started(raw, settings),
        })
    return found


ROWS = _rows()
IDS = [row["name"] for row in ROWS]


def test_the_sweep_reaches_the_pka_layered_rows():
    assert len(ROWS) == PKA_LAYERED_ROWS, IDS


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_both_of_a_rows_services_answer_more_than_one_request_at_a_time(row):
    """Both Agents, because each row has two services and the default is 1.

    The upper service is the row's own ``driver_service``; the lower Agent's
    comes from the shared ``aisle_pka_*`` base config, so this row says it in
    its own ``base_patch`` rather than in that shared file -- the standalone
    aisle rows are not part of this decision and keep the default.

    The number and what it does and does not fix are on
    :data:`SERVICE_CONCURRENCY`.
    """
    assert row["upper_service_concurrency"] == SERVICE_CONCURRENCY, (
        "the upper Agent's service still answers %r request(s) at a time: %s"
        % (row["upper_service_concurrency"], row["name"]))
    if row["shared_driver"]:
        # No service of its own, so no limit of its own to assert: see
        # SERVICE_CONCURRENCY for what bounds it instead.
        lower = row["lower_as_started"]
        assert lower.get("driver_service") is None and lower.get("served_driver"), (
            "%s shares its Driver, yet the lower run as started still declares a service of its own"
            % row["name"])
        return
    assert row["lower_service_concurrency"] == SERVICE_CONCURRENCY, (
        "the lower Agent's service still answers %r request(s) at a time: %s"
        % (row["lower_service_concurrency"], row["name"]))


def test_the_default_this_row_departs_from_is_still_one():
    """A negative control: the value above is a departure, not a restatement.

    If the platform default ever became 8 as well, the clause above would pass
    without the configurations saying anything, and the next person to read it
    would conclude these rows had decided something they had not.
    """
    from multivac_rsi.driver_service import DriverServiceBinding
    assert DriverServiceBinding.max_concurrent_requests == 1
    assert SERVICE_CONCURRENCY > DriverServiceBinding.max_concurrent_requests


def test_the_default_child_wall_limit_is_read_from_the_dataclass_not_copied():
    """A negative control for the one default these clauses can fall back on."""
    assert isinstance(ChildLimits.timeout_s, float) and ChildLimits.timeout_s > 0
    assert ChildLimits().timeout_s == ChildLimits.timeout_s


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_lower_session_lease_covers_the_session_it_hosts(row):
    assert row["lower_session_lease_s"] >= row["lower_session_s"], (
        "%s: the lower Agent's session is %.0f s and the lease that hosts it ends at %.0f s"
        % (row["name"], row["lower_session_s"], row["lower_session_lease_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_child_wall_limit_outlasts_the_lower_wall(row):
    assert row["child_wall_limit_s"] >= row["lower_wall_s"], (
        "%s: the layer stops its child at %.0f s while the child's own wall is %.0f s, "
        "so the lower run loses its ending to the parent's limit"
        % (row["name"], row["child_wall_limit_s"], row["lower_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_upper_session_lease_outlasts_the_upper_wall(row):
    assert row["upper_session_lease_s"] >= row["upper_wall_s"], (
        "%s: the upper Agent's session lease ends at %.0f s and the run's wall is %.0f s"
        % (row["name"], row["upper_session_lease_s"], row["upper_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_upper_wall_outlasts_the_child_wall_limit(row):
    """The outermost ring: the parent must still be alive to collect the child."""
    assert row["upper_wall_s"] >= row["child_wall_limit_s"], (
        "%s: the run's wall is %.0f s and it allows its child %.0f s, so the parent can be "
        "gone before the child it has to finalize" % (row["name"], row["upper_wall_s"],
                                                      row["child_wall_limit_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_candidate_stays_served_through_the_childs_whole_wall(row):
    """The ending evaluates a candidate, so the service that serves it has to live."""
    assert row["lower_driver_ttl_s"] >= row["lower_wall_s"], (
        "%s: the Driver service's lease ends at %.0f s and the child's wall is %.0f s, so the "
        "final protocol has nothing to talk to"
        % (row["name"], row["lower_driver_ttl_s"], row["lower_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_evaluation_execution_window_holds_two_held_out_waves(row):
    """What the harness guard asks of the standalone configuration, asked of the
    assembled lower run: when the worker's warm-up fails it runs the first
    session alone and then the rest, so two held-out waves can run back to back.
    """
    needed = WARM_TIMEOUT_S + 2 * row["held_out_wave_s"] + 1800
    assert row["evaluation_execution_s"] >= needed, (
        "%s: the evaluation's execution window is %.0f s and two held-out waves of %.0f s with "
        "the warm-up and a margin need %.0f s"
        % (row["name"], row["evaluation_execution_s"], row["held_out_wave_s"], needed))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_child_session_ends_its_whole_ending_before_its_own_wall(row):
    """The clause pkasmoke08-20261123zb needed, for every call the ending makes.

    The first version of this clause allowed one wave, and the ending declared
    here is four evaluation calls (``_finalization_calls``): a single held-out
    session that ran to its 14400 s deadline would have put ``held_out`` back
    at null, which is the failure this branch exists to fix.
    """
    margin = row["lower_wall_s"] - row["lower_session_s"]
    needed = row["finalization_calls"] * row["held_out_wave_s"] + RESULT_WRITE_S
    assert margin >= needed, (
        "%s: the child's session ends %.0f s before its wall, and its ending needs %.0f s "
        "(%d evaluation calls of one %.0f s held-out wave each, plus %.0f s to choose and "
        "write), so the final protocol is cut off and held_out stays null"
        % (row["name"], margin, needed, row["finalization_calls"], row["held_out_wave_s"],
           RESULT_WRITE_S))


#: The pKa package's ``budget.wall_s``, a ceiling (``budget_ceilings``): a run
#: configuration can tighten it and never raise it. 518400 s (6 d), raised from
#: 345600 s on 2026-11-28 under the user's standing decision
#: "排队不计时先用扩大大量的预算解决" (queue time does not stop the clock; meet it with a much
#: larger budget for now). Measured on ``pkasmoke08-20261123zb``: one attempt
#: about 2.3 h, so 30 attempts plus the reference and the ending are about 92 h
#: with no queue time at all, and 345600 s left a formal lower run no room to
#: queue for a card.
PACKAGE_WALL_CEILING_S = 518400


def _package_wall_s():
    spec = json.loads((ROOT / "examples/task_packages" / PACKAGE / "task_spec.json").read_text())
    assert "wall_s" in spec["extra"]["budget_ceilings"], "the package wall is no longer a ceiling"
    return spec["budget"]["wall_s"]


def test_the_package_wall_ceiling_is_the_recorded_one():
    assert _package_wall_s() == PACKAGE_WALL_CEILING_S


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_lower_wall_fits_under_the_package_ceiling(row):
    """A lower wall above the ceiling is not a longer run: the package wins and
    every clock above it in this file was computed for a wall that never applies."""
    assert row["lower_wall_s"] <= _package_wall_s(), (
        "%s: the lower run asks for a %.0f s wall and its package caps wall_s at %.0f s"
        % (row["name"], row["lower_wall_s"], _package_wall_s()))


@pytest.mark.parametrize("name", IDS)
def test_the_run_names_the_zero_card_pool_its_lower_run_inherits(name):
    """pkasmoke08-20261128a died here, before anything was scored.

    A config naming no pool gets the site's carded rjob pool, and a 0-card
    lease there matches no node: the upper Agent's CPU lease sat pending for
    1800 s and the run stopped with ``PlacementTimeout``. A run-level
    ``placement`` names the CPU pool once; ``launch_example`` hands it to the
    lower run, so the lower Agent and evaluator leases land there too.
    """
    raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
    placement = raw.get("placement") or {}
    assert placement.get("charged_group") == "{site:cpu_charged_group}", (name, placement)
    assert placement.get("namespace") == "{site:cpu_namespace}", (name, placement)
    assert (placement.get("placement_timeout_s") or {}).get("default", 0) >= 21600, (name, placement)


#: The pKa package's ``budget.gpu_s``, a ceiling like its wall. 709200 s,
#: raised from 540000 s on 2026-11-29; the user's word, verbatim: "调高".
#: Why: a weights lower run (#7) holds its serving card for up to its 514800 s
#: wall and trains on top of that, and a lease is charged only when it ends, so
#: at release 540000 would have been exceeded after the fact. 709200 is that
#: serving wall plus the 194400 s the weights arm had for training before the
#: wall was raised (540000 - 345600).
PACKAGE_GPU_CEILING_S = 709200
#: What a formal weights row's child has for training on top of its serving card.
TRAINING_ALLOWANCE_S = 194400


def _package_budget():
    spec = json.loads((ROOT / "examples/task_packages" / PACKAGE / "task_spec.json").read_text())
    return spec


def test_the_package_gpu_ceiling_is_the_recorded_one():
    spec = _package_budget()
    assert "gpu_s" in spec["extra"]["budget_ceilings"], "the package gpu_s is no longer a ceiling"
    assert spec["budget"]["gpu_s"] == PACKAGE_GPU_CEILING_S


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_child_gpu_budget_fits_under_the_package_ceiling(row):
    """The layer's ``budget`` is written into the child's own budget overrides
    (``child_runs._bounded_budget``), and the package can only tighten it."""
    assert row["child_gpu_s"] <= _package_budget()["budget"]["gpu_s"], (
        "%s: the child is given %.0f card-seconds and its package caps gpu_s at %.0f"
        % (row["name"], row["child_gpu_s"], _package_budget()["budget"]["gpu_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_upper_gpu_budget_holds_its_child_and_its_own_card(row):
    """The parent is charged the child's usage and its own service for its whole wall."""
    assert row["upper_gpu_s"] >= row["child_gpu_s"] + row["upper_wall_s"], (
        "%s: the run has %.0f card-seconds for a child of %.0f and its own card over a %.0f s wall"
        % (row["name"], row["upper_gpu_s"], row["child_gpu_s"], row["upper_wall_s"]))


@pytest.mark.parametrize(
    "row", [r for r in ROWS if r["name"].startswith("accept_") and r["lower_subject"] == "driver_weights"],
    ids=lambda r: r["name"])
def test_a_formal_weights_child_can_serve_its_whole_wall_and_still_train(row):
    """Formal rows only: the smoke sizes its own shorter training allowance.

    On a shared row the serving card is the upper run's and is charged there,
    so the child's budget has to hold its training only; the 709200 it keeps
    is the ceiling the user raised it to, and a ceiling only ever refuses.
    """
    if row["shared_driver"]:
        assert row["child_gpu_s"] >= TRAINING_ALLOWANCE_S, row["name"]
        return
    assert row["child_gpu_s"] >= row["lower_driver_ttl_s"] + TRAINING_ALLOWANCE_S, (
        "%s: the child has %.0f card-seconds, its serving card alone may use %.0f, and training "
        "needs %.0f more" % (row["name"], row["child_gpu_s"], row["lower_driver_ttl_s"],
                             TRAINING_ALLOWANCE_S))


def test_the_formal_weights_row_is_reached():
    """A negative control: the clause above has a row to bite on."""
    assert [r["name"] for r in ROWS
            if r["name"].startswith("accept_") and r["lower_subject"] == "driver_weights"] == [
        "accept_07_pka_layer2_qwen27b_dsh.json",
        "accept_07b_pka_layer2_all_latest_qwen27b_dsh.json",
    ]


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_pka_layered_rows_share_one_driver(row):
    """See :data:`SHARED_DRIVER_ROWS` for the run this is from."""
    assert row["shared_driver"] is (row["name"] in SHARED_DRIVER_ROWS), (
        "%s: shared_with_lower_layers is %r" % (row["name"], row["shared_driver"]))


@pytest.mark.parametrize("row", [r for r in ROWS if r["shared_driver"]], ids=lambda r: r["name"])
def test_a_shared_row_says_nothing_about_a_lower_service_that_never_runs(row):
    """Settings for the lower run's own service would be read as in force."""
    assert not any(row["lower_base_patch_driver"]), row["name"]


#: The base revision a shared weights row's upper service declares, so that it
#: compares equal to the base the lower run's self-iteration starts from.
SHARED_BASE_REVISION = "local-8bcbfaff14b2"


@pytest.mark.parametrize(
    "row", [r for r in ROWS if r["shared_driver"] and r["lower_subject"] == "driver_weights"],
    ids=lambda r: r["name"])
def test_a_shared_weights_row_declares_the_base_its_lower_run_starts_from(row):
    """Without it the check refuses the row ("in base_revision"); with a
    different one the runtime attach would bind the lower to another base."""
    assert row["lower_base_revision"] == SHARED_BASE_REVISION, row["name"]
    assert row["upper_base_revision"] == row["lower_base_revision"], (
        "%s: the upper service declares base_revision %r and the lower run starts from %r"
        % (row["name"], row["upper_base_revision"], row["lower_base_revision"]))


def test_both_weights_rows_are_reached_by_the_revision_clause():
    assert sorted(r["name"] for r in ROWS
                  if r["shared_driver"] and r["lower_subject"] == "driver_weights") == [
        "accept_07_pka_layer2_qwen27b_dsh.json",
        "accept_07b_pka_layer2_all_latest_qwen27b_dsh.json",
        "smoke_07_pka_layer2_qwen27b_dsh.json",
        "smoke_07b_pka_layer2_all_latest_qwen27b_dsh.json",
    ]


def test_the_shared_rows_are_reached():
    assert {r["name"] for r in ROWS if r["shared_driver"]} == SHARED_DRIVER_ROWS
