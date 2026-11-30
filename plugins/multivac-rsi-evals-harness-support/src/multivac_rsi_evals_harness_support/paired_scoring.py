"""Shared paired-reference receipts, gain calculation, outcomes, and split tracking."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

TASK_RECORD_FILE = "result.json"
PAIRED_GAIN = "paired_scored_gain"


def round_task_scores(
    round_dir: str | Path,
    *,
    record_file: str = TASK_RECORD_FILE,
    score_field: str = "overall_score",
    subject: str = "evaluation",
    error_label: str = "parent",
) -> dict[str, tuple[float, bool]]:
    """Read each task's ``(score, scored)`` pair from one round's per-task records."""
    out: dict[str, tuple[float, bool]] = {}
    for path in sorted(Path(round_dir).glob("task-*/" + record_file)):
        label = path.name if error_label == "name" else path.parent.name
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"{subject} task record cannot be read: {label}") from error
        task_id, score = record.get("task_id"), record.get(score_field)
        if (
            not isinstance(task_id, str)
            or not task_id
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
        ):
            raise ValueError(f"{subject} task record has no task id and {score_field}: {label}")
        out[task_id] = (float(score), bool(record.get("scored")))
    return out


def checked_reference_receipt(
    receipt: Mapping[str, object],
    *,
    fingerprint: str,
    what: str,
    expected_model: str | None = None,
    subject: str = "evaluation",
    reference_label: str = "reference",
) -> Mapping[str, object]:
    """Validate that a reference receipt matches this evaluator protocol and bound reference."""
    if receipt.get("evaluator_fingerprint") != fingerprint:
        raise ValueError(f"{subject} {what} was measured under a different protocol")
    if expected_model is not None and receipt.get("model_fingerprint") != expected_model:
        raise ValueError(f"{subject} {what} differs from the bound {reference_label}")
    return receipt


def paired_reference_round(
    context: Mapping[str, object],
    *,
    fingerprint: str,
    expected_model: str | None = None,
    subject: str = "evaluation",
    reference_label: str = "reference",
) -> tuple[Path, Mapping[str, object]] | None:
    """Resolve and validate ``context["paired_reference"]`` as ``(round_dir, receipt)``, or ``None``."""
    paired = context.get("paired_reference")
    if paired is None:
        return None
    run_dir = paired.get("run_dir") if isinstance(paired, Mapping) else None
    if not isinstance(run_dir, str) or not run_dir:
        raise ValueError(f"{subject} paired reference must say where its round is")
    receipt_path = Path(run_dir) / "receipt.json"
    if not receipt_path.is_file():
        raise ValueError(f"{subject} paired reference round has no receipt")
    return Path(run_dir), checked_reference_receipt(
        json.loads(receipt_path.read_text(encoding="utf-8")),
        fingerprint=fingerprint,
        what="paired reference receipt",
        expected_model=expected_model,
        subject=subject,
        reference_label=reference_label,
    )


def baseline_round_dir(baseline: Mapping[str, object], *, subject: str = "evaluation") -> Path:
    """Return the round directory containing per-task records for a baseline receipt."""
    artifact = baseline.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        raise ValueError(f"{subject} baseline receipt does not say where its round is")
    return Path(artifact).parent


def paired_scored_gain(
    results: Sequence[object],
    reference_dir: str | Path,
    *,
    score_attr: str = "overall_score",
    record_file: str = TASK_RECORD_FILE,
    score_field: str = "overall_score",
    subject: str = "evaluation",
    error_label: str = "parent",
) -> tuple[float, int]:
    """Mean score gain over tasks scored by both candidate and reference, and intersection size."""
    reference = round_task_scores(
        reference_dir,
        record_file=record_file,
        score_field=score_field,
        subject=subject,
        error_label=error_label,
    )
    both = [
        (float(getattr(item, score_attr)), reference[item.task_id][0])
        for item in results
        if item.scored and reference.get(item.task_id, (0.0, False))[1]
    ]
    if not both:
        return 0.0, 0
    return (sum(c for c, _ in both) - sum(r for _, r in both)) / len(both), len(both)


def checked_paired_scored_gain(
    results: Sequence[object],
    reference_dir: str | Path,
    *,
    where: str,
    score_attr: str = "overall_score",
    record_file: str = TASK_RECORD_FILE,
    score_field: str = "overall_score",
    subject: str = "evaluation",
    error_label: str = "parent",
) -> tuple[float, int]:
    """Return ``paired_scored_gain`` or refuse when the two arms share zero scored tasks."""
    gain, count = paired_scored_gain(
        results,
        reference_dir,
        score_attr=score_attr,
        record_file=record_file,
        score_field=score_field,
        subject=subject,
        error_label=error_label,
    )
    if count == 0:
        scored = sum(1 for item in results if item.scored)
        raise ValueError(
            f"{subject} {where} has nothing to compare: no task was scored by both this round "
            f"({scored} of {len(results)} scored) and the reference round {Path(reference_dir).name}. "
            "A paired gain of 0.0 would read as 'no change'; the comparison was not made."
        )
    return gain, count


def task_outcome(
    result: object,
    *,
    require_allowed_error_when_scored: bool = False,
    scored_error_values: frozenset[str] = frozenset(),
    scored_error_prefixes: tuple[str, ...] = (),
    force_error_prefixes: tuple[str, ...] = (),
    timeout_attr: str = "timed_out",
) -> str:
    """Classify a single task result into ``multivac_rsi.outcome_classes``."""
    from multivac_rsi import outcome_classes

    error = getattr(result, "error", None)
    scored = bool(getattr(result, "scored", False))
    if scored:
        if not require_allowed_error_when_scored:
            return outcome_classes.SCORED
        if (
            error is None
            or error in scored_error_values
            or (scored_error_prefixes and error.startswith(scored_error_prefixes))
        ):
            return outcome_classes.SCORED
    if force_error_prefixes and (error or "").startswith(force_error_prefixes):
        return outcome_classes.ERROR
    return outcome_classes.TIMEOUT if getattr(result, timeout_attr, False) else outcome_classes.ERROR


def task_outcomes(
    results: Sequence[object],
    *,
    outcome_fn: Callable[[object], str],
    key_fn: Callable[[int, object], str],
    unique_key_fn: Callable[[object], object] | None = None,
    score_attr: str = "overall_score",
    metric: str = "overall_score",
    duplicate_error: str = "task ids must be unique within one evaluation",
) -> dict[str, object]:
    """Summarize outcome classes and scores across a round's task results."""
    from multivac_rsi import outcome_classes

    if unique_key_fn is not None:
        if len({unique_key_fn(r) for r in results}) != len(results):
            raise ValueError(duplicate_error)
    classes: dict[str, str] = {}
    scores: dict[str, float] = {}
    for index, result in enumerate(results):
        key = key_fn(index, result)
        if key in classes:
            raise ValueError(duplicate_error)
        classes[key] = outcome_fn(result)
        scores[key] = float(getattr(result, score_attr))
    return outcome_classes.summarize(classes, scores, metric=metric)


class TaskSetSplits:
    """Pinned task splits for gate/held-out evaluation with disjointness and manifest checks."""

    SUBJECT: str = "evaluation"
    REQUIRE_HELD_OUT: bool = False
    PROTOCOL_PROFILE_KEYS: tuple[str, ...] = ("id", "sha256", "upstream_git_commit")

    def __init__(self, profiles: Mapping[str, Mapping[str, object]], *, gate: str):
        if not profiles:
            raise ValueError(f"an {self.SUBJECT} evaluator binds at least one task set")
        if gate not in profiles:
            raise ValueError(f"the {self.SUBJECT} split a run scores its attempts on must be one of its profiles")
        if self.REQUIRE_HELD_OUT and set(profiles) == {gate}:
            raise ValueError(
                f"a {self.SUBJECT} weights evaluator binds a held-out split besides the gate "
                "split its attempts are scored on: with the gate split alone nothing "
                "is registered with the run's training guard"
            )
        self.profiles = {
            split: {**dict(profile), "id": profile.get("id", split)}
            for split, profile in profiles.items()
        }
        self.gate = gate
        self.tasks: dict[str, tuple[object, ...]] = {}
        self.manifests: dict[str, Mapping[str, object]] = {}

    @classmethod
    def load_with(
        cls,
        profile_names: Sequence[str],
        *,
        gate: str,
        loader: Callable[[str], Mapping[str, object]],
    ):
        """Load named profiles via ``loader`` and construct a validated ``TaskSetSplits``."""
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{cls.SUBJECT} task_profiles must name at least one profile, each once")
        return cls({name: loader(name) for name in names}, gate=gate)

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.profiles)

    def upstream_commit(self) -> str:
        commits = {profile["upstream_git_commit"] for profile in self.profiles.values()}
        if len(commits) != 1:
            raise ValueError(f"{self.SUBJECT} task profiles pin different upstream revisions")
        return commits.pop()

    def parse_splits(
        self,
        source_root: Path,
        *,
        parse_split_fn: Callable[[Path, str, Mapping[str, object]], Sequence[object]],
        task_key_fn: Callable[[object], object],
        manifest_fn: Callable[[Sequence[object]], Mapping[str, object]],
    ) -> None:
        """Parse and validate every split against ``source_root``, enforcing disjointness."""
        seen: dict[object, str] = {}
        for split, profile in self.profiles.items():
            tasks = tuple(parse_split_fn(source_root, split, profile))
            for task in tasks:
                key = task_key_fn(task)
                if key in seen and seen[key] != split:
                    raise ValueError(
                        f"{self.SUBJECT} splits {seen[key]} and {split} share a task: "
                        "an attempt split and a held-out split must be disjoint"
                    )
                seen[key] = split
            self.tasks[split] = tasks
            self.manifests[split] = manifest_fn(tasks)

    def of(self, split: str) -> tuple[object, ...]:
        if split not in self.tasks:
            raise ValueError(f"this {self.SUBJECT} evaluator binds no task set for split {split!r}")
        return self.tasks[split]

    def manifest(self, split: str) -> Mapping[str, object]:
        if split not in self.manifests:
            raise ValueError(f"this {self.SUBJECT} evaluator binds no task set for split {split!r}")
        return self.manifests[split]

    def assert_manifest_unchanged(
        self,
        split: str,
        *,
        manifest_fn: Callable[[Sequence[object]], Mapping[str, object]],
    ) -> None:
        if manifest_fn(self.of(split)) != self.manifest(split):
            raise ValueError(f"{self.SUBJECT} task input manifest differs from evaluator preparation")

    def protocol(self) -> dict[str, object]:
        return {
            "gate": self.gate,
            "profiles": {
                split: {key: profile[key] for key in self.PROTOCOL_PROFILE_KEYS}
                for split, profile in sorted(self.profiles.items())
            },
            "input_manifests": {split: self.manifests[split] for split in sorted(self.manifests)},
        }

    def freeze_record(self) -> dict[str, object]:
        return {
            "gate_split": self.gate,
            "task_counts": {split: len(tasks) for split, tasks in sorted(self.tasks.items())},
        }


__all__ = [
    "PAIRED_GAIN",
    "TASK_RECORD_FILE",
    "TaskSetSplits",
    "baseline_round_dir",
    "checked_paired_scored_gain",
    "checked_reference_receipt",
    "paired_reference_round",
    "paired_scored_gain",
    "round_task_scores",
    "task_outcome",
    "task_outcomes",
]
