"""One instruction, one breakdown, one short loop, one write-back: end to end.

Run it::

    PYTHONPATH=src python3 scripts/dsh_instruction_path.py \
        --out artifacts/dsh-instruction-path

This walks the one way of using the platform where a person talks to an
ordinary coding harness and the platform runs an improvement loop behind it. It
is **not an arm of anything**. Everything it creates is named
``dsh-instruction`` so it cannot be mistaken for an epfl6 arm, it asks for no
compute, and it launches no run: step three is the platform's existing
machinery and this script stops at proving the rendered configuration is
accepted by it.

What runs for real here and what does not is recorded in ``summary.json``
rather than described in prose, because the point of this script is to be
checkable. In particular two things are stood in for, and the artifact says so:

* **the agent.** The breakdown is read from a file and the skill edits are made
  by this script. What is being demonstrated is the execution of a position the
  platform does not perform, and the write-back of what the loop produced --
  not an agent producing improvements.
* **the external reporter.** The result of the deployed experiment is deposited
  by this script through the same public entry point (:func:`human_step.report`)
  that a person or a webhook would use. That is the interface, not a shortcut
  past it: the platform cannot do better than receive what it is told.

The second round deliberately gets no answer, and waits out a real three-second
deadline to show the ``unreturned`` outcome, because a loop that only works
when the external experiment comes back is not a loop that survives contact
with one.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from multivac_rsi.evidence_kind import (  # noqa: E402
    EvidenceKind,
    EvidenceKindError,
    kind_of,
    mark,
    one_kind,
)
from multivac_rsi.human_step import (  # noqa: E402
    DEFAULT_DEADLINE_S,
    Outcome,
    OutsideDesk,
    execute_human_step,
    execute_outside_step,
    report,
)
from multivac_rsi.loop_structure import (  # noqa: E402
    Performer,
    Position,
    Step,
    agent_operation,
)
from multivac_rsi.improvement_object import (  # noqa: E402
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.instruction_breakdown import (  # noqa: E402
    FAITHFULNESS_COMPARISONS,
    FAITHFULNESS_UNCHECKED,
    Breakdown,
    front_door_prompt,
    read_breakdown,
)
from multivac_rsi.write_back import (  # noqa: E402
    WriteBackLog,
    WriteBackMode,
    WriteBackTarget,
    write_back,
)

#: The name everything this script creates carries.
USAGE = "dsh-instruction"

INSTRUCTION = (
    "Our LUT-6 mapper is leaving too many LUTs on the EPFL circuits. Get it "
    "under the baseline on instances we have not tuned on, four CPUs at a "
    "time, and when something works put the mapping skill into the harness we "
    "actually ship. The numbers have to come off the real fleet, not a "
    "simulator."
)

#: The breakdown a dsh agent is asked to produce from that instruction. Read
#: from a file in this script: see the module docstring, and ``agent`` in
#: summary.json, which records that this was not a live harness turn.
BREAKDOWN = {
    "instruction": INSTRUCTION,
    "task_package": "../../examples/task_packages/epfl_lut6_synthesis",
    "metric": "mean_lut_ratio",
    "objective": "minimize",
    "counts_as_improvement": {"compared_to": "baseline-solver", "margin": 0.0,
                              "split": "test"},
    "budget": {"max_cpu_per_lease": 4},
    "evidence_kind": "real_deployment",
    "outside_step": {
        "asks": ("Map the production netlists with the solver at the path handed "
                 "over, and report the mean LUT-6 ratio against baseline-solver. "
                 "Decline if there is no maintenance window."),
        "position": "change->experiment",
        "name": "deploy_on_the_real_fleet",
        "deadline_s": 3.0,
    },
    "write_back": {
        "dsh-instruction-harness": {"destination": "harness-we-ship",
                                    "parts": ["skills"], "mode": "copy"},
    },
    "note": ("The instruction says 'under the baseline' without a margin, so the "
             "margin is 0.0 rather than a number nobody asked for."),
}

#: The skill the loop changes. Two rounds, two versions of one file.
SKILL_ROUNDS = (
    "# LUT-6 mapping\n\nCut-enumerate to depth 6, then area-recover twice.\n",
    "# LUT-6 mapping\n\nCut-enumerate to depth 6, area-recover twice, then\n"
    "re-map the critical path only.\n",
)


#: What the checkout root is replaced with in the artifacts left behind.
REPO_PLACEHOLDER = "{repo}"


def sanitise(out: Path) -> list[str]:
    """Replace this deployment's checkout root in everything left behind.

    A version manifest and a write-back record name absolute locations,
    because that is what a version *is* -- a reference to where the object
    already lives. Those are facts about one machine, and an artifact in the
    repository must carry none. Returns the files that were rewritten, so the
    summary can say which of them are not verbatim.
    """
    rewritten: list[str] = []
    for path in sorted(out.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if str(ROOT) not in text:
            continue
        path.write_text(text.replace(str(ROOT), REPO_PLACEHOLDER), encoding="utf-8")
        rewritten.append(relative(path))
    return rewritten


def relative(path: Path) -> str:
    """Repo-relative where possible: an artifact must carry no deployment path."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


class Journal:
    """What ran, what was stood in for, and what was not reached."""

    def __init__(self) -> None:
        self.steps: list[dict] = []
        self.notes: list[str] = []

    def step(self, number: int, name: str, state: str, **detail) -> None:
        if state not in {"ran", "stood_in_for", "not_reached"}:
            raise ValueError(f"unknown state {state!r}")
        self.steps.append({"step": number, "name": name, "state": state, **detail})
        print(f"[{state:>12}] step {number}: {name}")
        for key, value in detail.items():
            print(f"               {key}: {value}")


def step_one_and_two(out: Path, journal: Journal) -> Breakdown:
    """The instruction, the prompt dsh would be given, and the breakdown back."""
    (out / "instruction.txt").write_text(INSTRUCTION + "\n", encoding="utf-8")
    prompt = front_door_prompt(
        INSTRUCTION, task_packages=("examples/task_packages/epfl_lut6_synthesis",))
    (out / "front_door_prompt.txt").write_text(prompt, encoding="utf-8")
    journal.step(1, "a person instructs the harness", "ran",
                 prompt=relative(out / "front_door_prompt.txt"),
                 note="the prompt is the instruction verbatim plus the answer format")

    workspace = out / "agent-workspace"
    (workspace / ".rsi").mkdir(parents=True, exist_ok=True)
    (workspace / ".rsi" / "breakdown.json").write_text(
        json.dumps(BREAKDOWN, indent=2) + "\n", encoding="utf-8")
    breakdown = read_breakdown(workspace)
    (out / "breakdown.json").write_text(
        json.dumps(breakdown.to_dict(), indent=2) + "\n", encoding="utf-8")
    journal.step(2, "the agent breaks the instruction into configuration",
                 "stood_in_for",
                 read_from=relative(workspace / ".rsi" / "breakdown.json"),
                 agent="none: no harness turn was run, the document was written here",
                 faithfulness=breakdown.faithfulness,
                 unchecked=FAITHFULNESS_UNCHECKED)
    journal.notes.append(
        "step 2 has no check at all. What one would have to compare: "
        + " | ".join(FAITHFULNESS_COMPARISONS))
    return breakdown


def step_three(out: Path, breakdown: Breakdown, journal: Journal) -> None:
    """The breakdown lands in a configuration the platform's loader accepts."""
    base = json.loads((ROOT / "examples" / "run_configs"
                       / "epfl_lut6_synthesis_configured.json").read_text(encoding="utf-8"))
    base["run_dir"] = "{site:rsi_root}/runs/" + USAGE + "-NOT-LAUNCHED"
    rendered = breakdown.render(base)
    config = out / f"{USAGE}-run-config.json"
    config.write_text(json.dumps(rendered, indent=2) + "\n", encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, "-m", "multivac_rsi.run_config", str(config), "--check"],
        capture_output=True, text=True, cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=False)
    # Only named keys are kept: a check's full output can carry resolved
    # deployment values, and an artifact in the repo must carry none.
    verdict = {"returncode": checked.returncode}
    try:
        answer = json.loads((checked.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        verdict["output"] = "unparsed; see returncode"
    else:
        verdict.update({key: answer.get(key) for key in
                        ("ok", "mode", "task_id", "transport", "backend")})
    (out / "run_config_check.json").write_text(json.dumps(verdict, indent=2) + "\n",
                                               encoding="utf-8")
    journal.step(3, "the platform runs its iteration", "ran" if checked.returncode == 0
                 else "not_reached",
                 config=relative(config),
                 check="multivac_rsi.run_config --check returned "
                       f"{checked.returncode}",
                 launched="no: this script asks for no compute and starts no run",
                 note="step 3 is the platform's existing machinery; what is new "
                      "here is only that a breakdown renders a configuration it "
                      "accepts")


def step_four(out: Path, breakdown: Breakdown, journal: Journal) -> tuple:
    """Two laps. One external result comes back; the next one never does."""
    run = out / "run"
    declaration = ObjectDeclaration(
        object_id="dsh-instruction-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="skills", role=PartRole.SKILL, location="skills",
                          mutable=True),
               ObjectPart(name="runtime", role=PartRole.CONFIG,
                          location="runtime.json")),
        declared_by="agent")
    ledger = VersionLedger(run / "objects")
    desk = OutsideDesk(run / "outside")
    structure = breakdown.loop_structure()
    position, operation = structure.human_operations()[0]

    laps = []
    candidates: dict[int, Path] = {}
    for round_ in (1, 2):
        # One candidate root per lap. A version is a reference plus a digest
        # manifest, never a copy, so a lap that overwrote the previous lap's
        # files would destroy the earlier version's bytes while its record
        # still claimed them -- see the refusal recorded in step five.
        harness = run / "candidates" / f"lap-{round_}"
        (harness / "skills").mkdir(parents=True, exist_ok=True)
        (harness / "runtime.json").write_text('{"engine": "dsh"}\n', encoding="utf-8")
        (harness / "skills" / "lut6.md").write_text(SKILL_ROUNDS[round_ - 1],
                                                    encoding="utf-8")
        candidates[round_] = harness
        step = next(s for s in structure.steps(round_) if s.position is position)
        version = ledger.commit_boundary(
            declaration, harness, produced_by=step.id, author="agent",
            note=f"{USAGE} lap {round_}")

        if round_ == 1:
            # The external reporter answers while the platform is waiting,
            # through the entry point a person or a webhook would use. It can
            # only answer after the request exists, which is the whole order of
            # events: the platform asks, then somebody outside replies.
            answered = {"done": False}

            def answer(seconds: float, step_id: str = step.id) -> None:
                time.sleep(min(seconds, 0.2))
                if not answered["done"]:
                    report(desk.root, step_id, value=1.401,
                           reported_by="fleet-operator",
                           note="two racks, 48 production netlists")
                    answered["done"] = True
        else:
            def answer(seconds: float) -> None:  # nobody answers this one
                time.sleep(min(seconds, 1.0))

        began = time.time()
        result = execute_human_step(operation, step, desk=desk, sleep=answer, poll_s=1.0)
        laps.append({
            "round": round_, "step": step.id, "version": version.version_id,
            "outcome": result.outcome.value,
            "value": result.value, "waited_s": round(time.time() - began, 2),
            "evidence_kind": result.evidence.value})
        if result.outcome is Outcome.RETURNED:
            recorded = result.record(ledger, version.version_id)
            laps[-1]["recorded"] = {"metric": recorded.metric, "billed": recorded.billed,
                                    "evidence_kind": kind_of(recorded).value}
        else:
            laps[-1]["recorded"] = None

    journal.step(4, "evaluation comes from outside the platform", "ran",
                 position=position.value,
                 laps=json.dumps(laps),
                 reporter="stood in for by this script, through human_step.report",
                 deadline=f"{breakdown.outside_step.deadline_s:g}s here, "
                          f"{DEFAULT_DEADLINE_S:g}s by default",
                 note="lap 2 got no answer and ended unreturned; nothing was "
                      "recorded for it, because silence is not a measurement")
    (out / "laps.json").write_text(json.dumps(laps, indent=2) + "\n", encoding="utf-8")
    return ledger, laps, declaration, candidates, run


def the_other_branch(out: Path, ledger: VersionLedger, laps: list,
                     run: Path, journal: Journal) -> list:
    """The agent's own measure: the same desk, a different kind of claim.

    Step four has two branches and they share one execution path. This is the
    other one -- performer ``AGENT`` rather than ``HUMAN``, through the same
    ``OutsideDesk``, marked ``agent_set`` rather than ``real_deployment``. It is
    not part of the breakdown above, because a breakdown names one source for
    its measure; it is run here so both branches are exercised and not only
    described.
    """
    returned = next((lap for lap in laps if lap["outcome"] == "returned"), None)
    if returned is None:  # pragma: no cover
        return []
    operation = agent_operation(
        "score_with_my_own_measure",
        inputs=("candidate",),
        options={"asks": ("state the measure you are using and apply it to the "
                          "candidate, then report the number"),
                 "metric": "mean_lut_ratio", "objective": "minimize",
                 "deadline_s": 2.0})
    step = Step(round=1, position=Position.EXPERIMENT, index=0,
                operation=operation.name, performer=Performer.AGENT)
    desk = OutsideDesk(run / "outside")
    answered = {"done": False}

    def answer(seconds: float) -> None:
        time.sleep(min(seconds, 0.2))
        if not answered["done"]:
            report(desk.root, step.id, value=1.38, reported_by="agent",
                   note="my own measure: mean ratio over the 12 instances I kept back")
            answered["done"] = True

    result = execute_outside_step(operation, step, desk=desk, sleep=answer, poll_s=1.0)
    recorded = result.record(ledger, returned["version"])
    journal.notes.append(
        f"the agent branch ran on the same desk: {result.outcome.value}, "
        f"{result.value} marked {kind_of(recorded).value}")
    return [r for r in ledger.results(returned["version"])]


def the_guard(out: Path, ledger: VersionLedger, laps: list, rows: list,
              journal: Journal) -> None:
    """The three kinds of evidence cannot land in one comparison."""
    constructed = [{"metric": "mean_lut_ratio", "value": 1.926,
                    "detail": mark(EvidenceKind.SEALED)}]
    outcomes = {}
    for label, group in (
            ("reported and agent-set together", list(rows)),
            ("all three kinds together", list(rows) + constructed)):
        try:
            outcomes[label] = "pooled as " + one_kind(group).value \
                + " -- THIS IS A DEFECT"
        except EvidenceKindError as error:
            outcomes[label] = "refused: " + str(error)
    (out / "evidence_guard.json").write_text(json.dumps({
        "what_this_is": ("the two rows on the version are real -- one reported from "
                         "outside, one the agent's own measure. The sealed row is "
                         "constructed here, because this script measured nothing "
                         "with a sealed measure; it exists only to show the "
                         "three-way refusal"),
        "recorded_on_the_version": [r.to_dict() for r in rows],
        "constructed_sealed": constructed,
        "refusals": outcomes}, indent=2) + "\n", encoding="utf-8")
    for label, verdict in outcomes.items():
        journal.notes.append(f"the evidence guard, {label}: {verdict}")


def step_five(out: Path, ledger: VersionLedger, laps: list, breakdown: Breakdown,
              declaration, candidates: dict, run: Path, journal: Journal) -> None:
    """The product of the loop reaches the harness that ships, and is verified."""
    winner = next((lap for lap in laps if lap["outcome"] == "returned"), None)
    if winner is None:  # pragma: no cover - lap 1 answers in this script
        journal.step(5, "the product is written back", "not_reached",
                     note="no lap returned a result, so there is no product")
        return
    reference = 1.926
    improved = breakdown.counts_as_improvement.better(
        winner["value"], reference, objective=breakdown.objective)

    log = WriteBackLog(run / "write_back.jsonl")
    target = breakdown.write_back[0]
    destination = out / target.destination
    confirmed = log.append(write_back(
        ledger.get(winner["version"]),
        WriteBackTarget(object_id=target.object_id, destination=str(destination),
                        parts=target.parts, mode=target.mode,
                        declared_by=target.declared_by,
                        note=f"{USAGE}: the skill the loop produced")))

    # The other half of the interface: an object whose arrival nobody here can
    # confirm. No weights were trained in this script; the object is declared
    # over a file standing for a shard so that the reference mode is exercised
    # rather than described.
    weights_root = run / "weights"
    (weights_root / "shards").mkdir(parents=True, exist_ok=True)
    (weights_root / "shards" / "stand-in.safetensors").write_text(
        "not weights; a declared part so the reference mode runs\n", encoding="utf-8")
    weights_declaration = ObjectDeclaration(
        object_id="dsh-instruction-weights", kind=ObjectKind.WEIGHTS,
        parts=(ObjectPart(name="shards", role=PartRole.WEIGHTS, location="shards",
                          mutable=True),))
    weights_version = VersionLedger(run / "objects").commit_boundary(
        weights_declaration, weights_root, produced_by=winner["step"], author="agent")
    unconfirmed = log.append(write_back(weights_version, WriteBackTarget(
        object_id="dsh-instruction-weights", destination=str(out / "served-elsewhere"),
        note=f"{USAGE}: an object the platform cannot confirm arrived")))

    # A version is a reference plus a digest manifest. If the location it points
    # at is overwritten, its bytes are gone and no write-back of that version is
    # possible -- the refusal below is the correct outcome and the reason each
    # lap above gets its own candidate root.
    overwritten = candidates[winner["round"]] / "skills" / "lut6.md"
    kept = overwritten.read_text(encoding="utf-8")
    overwritten.write_text("something else entirely\n", encoding="utf-8")
    try:
        write_back(ledger.get(winner["version"]), WriteBackTarget(
            object_id=target.object_id, destination=str(out / "must-not-arrive"),
            parts=target.parts, mode=target.mode))
        refusal = "NOT REFUSED -- this is a defect"
    except Exception as error:  # noqa: BLE001 - the refusal is what is recorded
        refusal = f"{type(error).__name__}: {error}"
    finally:
        overwritten.write_text(kept, encoding="utf-8")
    (out / "stale_version_refusal.json").write_text(json.dumps({
        "what_this_is": ("after the write-back above succeeded, the location the "
                         "version points at was overwritten and the same write-back "
                         "attempted again"),
        "version": winner["version"], "refusal": refusal}, indent=2) + "\n",
        encoding="utf-8")

    journal.step(5, "the product is written back to the real thing", "ran",
                 improved=f"{winner['value']} vs reference {reference} "
                          f"({breakdown.objective}, margin "
                          f"{breakdown.counts_as_improvement.margin:g}) -> {improved}",
                 copied=f"{relative(destination)} verified={confirmed.verified}",
                 referenced=f"{relative(out / 'served-elsewhere')} "
                            f"verified={unconfirmed.verified}",
                 stale_version=refusal,
                 note="the copy was re-digested at the destination; the reference "
                      "was not and says so")
    journal.notes.append(
        "write-backs nobody can confirm: "
        + ", ".join(r.object_id for r in log.unconfirmed()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=f"artifacts/{USAGE}-path",
                        help="where the artifacts go, relative to the repo root")
    args = parser.parse_args(argv)
    out = (ROOT / args.out).resolve()
    # Start clean: an append-only ledger run twice would otherwise read as four
    # laps, which is exactly the kind of artifact nobody can check.
    for stale in ("run", "harness-we-ship", "served-elsewhere", "agent-workspace"):
        shutil.rmtree(out / stale, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    journal = Journal()
    breakdown = step_one_and_two(out, journal)
    step_three(out, breakdown, journal)
    ledger, laps, declaration, candidates, run = step_four(out, breakdown, journal)
    rows = the_other_branch(out, ledger, laps, run, journal)
    the_guard(out, ledger, laps, rows, journal)
    step_five(out, ledger, laps, breakdown, declaration, candidates, run, journal)

    rewritten = sanitise(out)
    summary = {
        "usage": USAGE,
        "what_this_is": ("one optional way of using the platform, walked end to end; "
                         "not a second product, not a mode, and not an arm of any "
                         "experiment"),
        "launched_any_run": False,
        "asked_for_compute": False,
        "steps": journal.steps,
        "notes": journal.notes,
        "stood_in_for": {
            "the agent": "no harness turn was run; the breakdown and the skill "
                         "edits were written by this script",
            "the external reporter": "the deployed result was deposited by this "
                                     "script through human_step.report, the same "
                                     "entry point a person or a webhook uses",
        },
        "paths_rewritten": {
            "files": rewritten,
            "why": ("a version manifest and a write-back record name absolute "
                    "locations, which are facts about one deployment; the "
                    "checkout root was replaced with " + REPO_PLACEHOLDER
                    + " so nothing about this machine is committed"),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                      encoding="utf-8")
    print("\nsummary: " + relative(out / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
