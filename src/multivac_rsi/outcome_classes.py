"""Per-item outcome classes of an evaluation, aggregated apart from its score.

An evaluation measures items -- instances, tasks, sessions -- and reports a
score averaged over them. Some items are not measurements: a session that ran
out its deadline or wrote no answer gets the task's penalty value, a cut-off
agent run gets a zero, and averaged in they read as measured scores. A pKa
mean of 7.20 was two 14.0 penalties beside two real errors of 0.044 and 0.756;
one more timed-out session moved it from 3.78 to 7.20 without any answer
getting worse.

An evaluation plugin says, per item, which of these happened by putting
:func:`summarize`'s record into its receipt's ``metadata["outcomes"]``:

``scored``
    The evaluator measured the item's answer; its score is a measurement.
``rejected``
    An answer was submitted, but the checker rejected it under the task's own
    rules (wrong format, out of range, unsafe), so it has no measured value.
``no_submission``
    The item ran to its end without submitting an answer.
``timeout``
    The item ran out of its time limit.
``error``
    The item failed for another reason: a crash, a nonzero exit, a checker or
    container fault.

Which class an item is in is the plugin's call -- only the plugin knows its
task -- and nothing here guesses one. The record carries the count per class,
each item's class, and the mean of the primary metric over the ``scored``
items only, so a reader sees "2 scored, 2 timeout, mean over the scored 0.40"
beside the reported 7.20.

It is **only** beside the score. The receipt's metrics, the primary metric,
gates, promotion and relative gaps are computed exactly as before and never
read it, and the Agent's feedback projection does not carry it. A receipt
without the record is ``unclassified``: readers say so instead of inferring
classes from scores.

Two readers act on it, on one condition: an evaluation whose record says
that no item was ``scored`` and that it lacked an error-free non-timeout
completion measured nothing (:func:`unmeasured`). When ``scored == 0``, at
least one ``rejected`` or ``no_submission`` unit with ``error == 0`` is a
valid zero/penalty measurement, while all-timeout, ``error > 0`` with
``scored == 0``, or all-error evaluations are refused. The Broker does not
complete such a candidate round or reference
(``EvalBroker._refuse_unmeasured_round``) and does not report such a final
evaluation as a score (``EvalBroker._submit_designated``). Their metrics are
still not changed, and a partial measurement (``scored > 0``) is a
measurement.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from multivac_rsi import legacy_identifiers

SCHEMA = "multivac_rsi.outcome_classes.v1"
#: Where an evaluation plugin puts the record in ``EvaluationReceipt.metadata``.
METADATA_KEY = "outcomes"
SCORED = "scored"
REJECTED = "rejected"
NO_SUBMISSION = "no_submission"
TIMEOUT = "timeout"
ERROR = "error"
#: Every class, in the order readers list them.
CLASSES = (SCORED, REJECTED, NO_SUBMISSION, TIMEOUT, ERROR)
#: What a reader reports for a receipt whose evaluation gave no classes.
UNCLASSIFIED = "unclassified"
CLASSIFIED = "classified"
#: A record that claims the schema but does not hold together.
MALFORMED = "malformed"


class OutcomeClassError(ValueError):
    """A plugin passed something that is not a valid outcome record."""


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summarize(classes: Mapping[str, str], scores: Mapping[str, float] | None = None, *,
              metric: str | None = None) -> dict:
    """The record an evaluation plugin puts under ``metadata["outcomes"]``.

    ``classes`` maps every evaluated item to one of :data:`CLASSES`.
    ``scores`` maps items to their own value of the primary metric -- the
    per-item numbers the reported score averages; with ``metric`` naming that
    metric, the record also holds the mean over the ``scored`` items. Every
    scored item must then have a finite score; the others' scores are not read.
    """
    if not isinstance(classes, Mapping) or not classes:
        raise OutcomeClassError("outcome classes need at least one item")
    counts = {name: 0 for name in CLASSES}
    by_item = {}
    for item in sorted(classes):
        value = classes[item]
        if not isinstance(item, str) or not item:
            raise OutcomeClassError("an outcome item id must be a nonempty string")
        if value not in counts:
            raise OutcomeClassError("unknown outcome class " + repr(value) + "; known: " + ", ".join(CLASSES))
        counts[value] += 1
        by_item[item] = value
    record = {"schema": SCHEMA, "items": len(by_item), "counts": counts, "classes": by_item}
    if metric is not None:
        if not isinstance(metric, str) or not metric or scores is None:
            raise OutcomeClassError("a scored mean needs the metric's name and the per-item scores")
        values = []
        for item, value in by_item.items():
            if value != SCORED:
                continue
            score = scores.get(item)
            if not _finite(score):
                raise OutcomeClassError("scored item " + repr(item) + " has no finite " + metric)
            values.append(float(score))
        record["metric"] = metric
        record["scored_mean"] = sum(values) / len(values) if values else None
    return record


def read(metadata) -> dict | None:
    """A receipt's outcome record, checked; None when it has none.

    Raises :class:`OutcomeClassError` when a record is present but does not
    hold together, so a reader can say "malformed" rather than "unclassified".
    """
    if not isinstance(metadata, Mapping) or METADATA_KEY not in metadata:
        return None
    record = metadata[METADATA_KEY]
    if not isinstance(record, Mapping) or legacy_identifiers.current(record.get("schema")) != SCHEMA:
        raise OutcomeClassError("outcome record has no " + SCHEMA + " schema")
    counts, items = record.get("counts"), record.get("items")
    if (not isinstance(counts, Mapping) or set(counts) != set(CLASSES)
            or any(not isinstance(counts[name], int) or isinstance(counts[name], bool) or counts[name] < 0
                   for name in CLASSES)
            or not isinstance(items, int) or isinstance(items, bool) or sum(counts.values()) != items):
        raise OutcomeClassError("outcome counts do not add up to the item count")
    out = {"items": items, "counts": {name: counts[name] for name in CLASSES}}
    if "metric" in record:
        mean = record.get("scored_mean")
        if not isinstance(record["metric"], str) or not (mean is None or _finite(mean)) \
                or (mean is None) != (counts[SCORED] == 0):
            raise OutcomeClassError("outcome scored_mean does not match its scored items")
        out["metric"] = record["metric"]
        out["scored_mean"] = None if mean is None else float(mean)
    return out


def unmeasured(record) -> bool:
    """Whether a checked record (:func:`read`) says an evaluation was unmeasured.

    An evaluation with ``items > 0`` is measured when:
    - at least one item was ``scored`` (``scored > 0``, partial measurement), or
    - ``scored == 0``, at least one item completed cleanly without timing out
      (``rejected + no_submission >= 1``), and ``error == 0`` (valid
      zero/penalty score).

    Otherwise -- all-timeout, timeout+error, all-error, or ``scored == 0`` with
    ``error > 0`` -- the evaluation is unmeasured (returns ``True``) and refused
    by the Broker.

    Missing or malformed inputs (non-mapping record, ``items <= 0``, non-mapping
    ``counts``, or any missing/non-int/bool/negative count among ``scored``,
    ``rejected``, ``no_submission``, and ``error``) return ``False`` so an
    ``unclassified`` or malformed record is never treated as a refusal here.
    """
    if not isinstance(record, Mapping):
        return False
    items, counts = record.get("items"), record.get("counts")
    if not isinstance(items, int) or isinstance(items, bool) or items <= 0:
        return False
    if not isinstance(counts, Mapping):
        return False
    parsed = {}
    for name in (SCORED, REJECTED, NO_SUBMISSION, ERROR):
        value = counts.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return False
        parsed[name] = value
    if parsed[SCORED] > 0:
        return False
    if (parsed[REJECTED] + parsed[NO_SUBMISSION]) >= 1 and parsed[ERROR] == 0:
        return False
    return True


def counts_text(record) -> str:
    """The per-class counts in reading order, for a refusal that names them.

    Every class, including the zeroes: a refusal that printed only the nonzero
    ones would read as if the others had not been looked at.
    """
    counts = record.get("counts") if isinstance(record, Mapping) else None
    counts = counts if isinstance(counts, Mapping) else {}
    return ", ".join("%s %d" % (name, int(counts.get(name) or 0)) for name in CLASSES)


def counts_row(record) -> dict:
    """The record's numbers as one flat mapping, for a trajectory row.

    ``TrajectoryJournal.append`` keeps a mapping one level deep and scalar:
    the values inside it that are not a bool, a number or a string are
    dropped, so a nested ``{"counts": {...}}`` reaches the row as ``{}`` and
    the counts are silently lost (measured 2026-11-26, on the first green run
    of this rule). The item total and the five class counts are therefore one
    flat level here, and stay nested where the medium is a JSON file -- a
    broker answer, a finalization, ``promotion.json``.
    """
    counts = record.get("counts") if isinstance(record, Mapping) else None
    counts = counts if isinstance(counts, Mapping) else {}
    items = record.get("items") if isinstance(record, Mapping) else None
    return {"items": int(items or 0),
            **{name: int(counts.get(name) or 0) for name in CLASSES}}


def report(metadata) -> dict:
    """What a reader shows for one receipt: the classes, or that there are none.

    Never raises. ``status`` is ``classified``, ``unclassified`` (the
    evaluation does not report classes) or ``malformed`` (it tried and the
    record does not hold together). Per-item classes stay in the receipt.
    """
    try:
        record = read(metadata)
    except OutcomeClassError as error:
        return {"status": MALFORMED, "reason": str(error)}
    if record is None:
        return {"status": UNCLASSIFIED}
    return {"status": CLASSIFIED, **record}


def _number(value) -> str:
    return format(value, ".6g") if _finite(value) else str(value)


def describe(outcome: Mapping | None) -> str:
    """One plain line for a console: ``4 items: 2 scored, 2 timeout; ...``."""
    status = (outcome or {}).get("status", UNCLASSIFIED)
    if status == MALFORMED:
        return "outcome classes: malformed record (" + str(outcome.get("reason", "")) + ")"
    if status != CLASSIFIED:
        return "outcome classes: not reported by this evaluation (unclassified)"
    counts = outcome["counts"]
    parts = [f"{counts[name]} {name}" for name in CLASSES if counts[name]]
    line = f"{outcome['items']} items: " + ", ".join(parts)
    if "metric" in outcome:
        scored = counts[SCORED]
        mean = outcome.get("scored_mean")
        line += (f"; {outcome['metric']} over the {scored} scored: {_number(mean)}" if scored
                 else f"; no scored item, so no {outcome['metric']} over scored items")
    return line


def combine(reports) -> dict:
    """Several receipts' :func:`report` values added up, for a view of more than one receipt.

    ``receipts`` says how many said nothing (``unclassified``) or could not be
    read (``malformed``) beside the ones counted, so a total never reads as
    covering receipts it does not. There is no mean here: receipts of one run
    may measure different splits, and a mean across them would be a new score.
    """
    seen = {CLASSIFIED: 0, UNCLASSIFIED: 0, MALFORMED: 0}
    counts = {name: 0 for name in CLASSES}
    for outcome in reports:
        status = (outcome or {}).get("status", UNCLASSIFIED)
        status = status if status in seen else MALFORMED
        seen[status] += 1
        if status == CLASSIFIED:
            for name in CLASSES:
                counts[name] += int(outcome["counts"][name])
    return {"status": CLASSIFIED if seen[CLASSIFIED] else UNCLASSIFIED, "receipts": seen,
            "items": sum(counts.values()), "counts": counts}


def describe_combined(combined: Mapping) -> str:
    """One plain line for :func:`combine`: ``over 3 of 5 receipts: 120 items: 104 scored, 16 timeout``."""
    seen = combined["receipts"]
    total = sum(seen.values())
    if not total:
        return "no receipt"
    if not seen[CLASSIFIED]:
        if total == 1:
            return "the one receipt does not report outcome classes (unclassified)"
        return f"none of {total} receipts reports outcome classes (unclassified)"
    line = f"over {seen[CLASSIFIED]} of {total} receipt{'' if total == 1 else 's'}: " + describe(combined)
    if seen[MALFORMED]:
        line += f" ({seen[MALFORMED]} malformed)"
    return line


__all__ = ["CLASSES", "CLASSIFIED", "ERROR", "MALFORMED", "METADATA_KEY", "NO_SUBMISSION", "OutcomeClassError",
           "REJECTED", "SCHEMA", "SCORED", "TIMEOUT", "UNCLASSIFIED", "combine", "describe", "describe_combined",
           "read", "report", "summarize"]
