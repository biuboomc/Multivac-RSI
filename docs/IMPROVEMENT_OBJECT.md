# The improvement object: declaration, version control, traceability

`src/multivac_rsi/improvement_object.py`. Tests: `tests/test_improvement_object.py`.

An *improvement object* is whatever a round changes. Before this module the
platform had one version-controlled object (`layers.HarnessVersions`, harness
text files only, identified by a whole-tree sha256) and one free-form string
describing a change (`changed_surface`, "prompt|train_script|skills|data|
weights", never checked against anything). Neither can carry weights, data, an
operator, or a loop.

## The three requirements

| Requirement | Where it lives |
| --- | --- |
| Declaration: kind, parts, which parts may change | `ObjectDeclaration` |
| Version control: identifiable versions, order and derivation, retrieval | `ObjectVersion`, `VersionLedger` |
| Traceability: which step produced a version, what it later obtained | `ObjectVersion.produced_by`, `VersionLedger.record_result`, `VersionLedger.trace` |

### Declaration

```python
ObjectDeclaration(
    object_id="l0.harness",
    kind=ObjectKind.HARNESS,
    declared_by="task",
    parts=(
        ObjectPart(name="agents", role=PartRole.PROMPT, location="AGENTS.md", mutable=True),
        ObjectPart(name="skills", role=PartRole.SKILL, location="skills", mutable=True),
        ObjectPart(name="limits", role=PartRole.CONFIG, location="limits.json"),
        ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=True),
    ),
)
```

`ObjectKind` is `harness | data | weights | operator | loop`. **`loop` is a
kind** because a layer is one whole three-block cycle whose improvement object
is the cycle below it; a `loop` declaration must name that lower object
(`inner_object_id`), so layering is a declaration rather than a separate
mechanism. Three layers is two nestings.

`PartRole` is **ours**, and the one thing it may not do is put the model's own
weights and the harness around it in the same bucket. An earlier version of
this module took FlashRSI's five — `prompt`, `skill`, `tool`, `runtime`,
`config` — and folded our vocabulary into them, so `weights`, `harness` and
`train_script` all became `runtime` and "the weights changed" and "the harness
changed" stopped being different recorded facts. The damage was visible in
this repository: the *same* object, the epfl6 solver program, was declared
`runtime` by the task package, `tool` by RSIHub's two algorithm packages and
`prompt` by FlashRSI's, because none of the five was for it.

The nine values are derived from what submissions actually said — the 3283
`changed_surface` strings (201 distinct) in the 121 run directories under this
deployment's run root — plus the vocabulary the platform already advertises to
every agent. Occurrences / distinct strings naming each:

| role | measured | what it is |
| --- | --- | --- |
| `solver` | 2168 / 144 | the program the candidate runs to do the task, no model in it |
| `data` | 979 / 19 | `training_data` alone is 903 in 17 runs: the most frequent value ever submitted |
| `config` | 373 / 44 | settings a part reads without its own code changing |
| `solution` | 366 / 45 | a stored answer served instead of recomputed (`certificates/*.json`, `answers.json`) |
| `train_script` | 127 / 44 | `train.py`, `run.sh`, a loss, a schedule, a batch size |
| `weights` | 121 / 37 | merged weights, low-rank deltas, a checkpoint |
| `prompt` | 45 / 20 | instruction text and templates handed to a model |
| `harness` | 43 / 17 | the scaffolding that runs the model rather than the model |
| `skill` | 0 in run records | kept on other evidence: the Monitor advertises `skills`, and `multivac_rsi/runner/skills_data` ships real skill files into an agent harness |

`runtime` is gone — it is the bucket this change exists to break up. `tool` is
gone too: one occurrence in 3283 (`solver/tools/reduce.py`) and there it was
part of a solver.

They are **part** roles and are unrelated to `multivac_rsi.spec.Role`, which is an
execution sandbox role (AGENT/TRAIN/INFER/ENV/WORKER).

`role_of()` maps the loose `changed_surface` tokens onto these. It covers the
tokens only: 93% of real submissions are a path (`solver/search/p006.py`) or a
whole sentence, and `role_of()` returns `None` for those, as it always has.
Guessing a role out of a path would be a classifier pretending to be a lookup.

### Talking to FlashRSI's algorithm

`flashrsi_role(role)` takes one of ours to one of their five, and there is no
inverse. It is many-to-one where their scheme is coarser:

| ours | theirs |
| --- | --- |
| `weights`, `harness`, `train_script` | `runtime` |
| `data`, `config`, `solution` | `config` |
| `solver` | `tool` |
| `prompt` | `prompt` |
| `skill` | `skill` |

That is the point rather than a concession: the loss happens at the boundary,
where their scheme has fewer words, and not inside our own records. Reading
their `runtime` back would have to guess which of weights, harness and
train_script it meant, which is exactly the conflation being removed, so the
function has no reverse. `tests/test_improvement_object.py` fails if a role is
added without deciding where it lands over there.

`FLASHRSI_ROLES` is the table; `FLASHRSI_PART_ROLES` is their five, and that is
the only place in `src/` their names appear.

### A record written before this

`RETIRED_PART_ROLES` names the two role strings that are no longer valid.
Reading a stored declaration or manifest that uses one raises
`ImprovementObjectError` rather than relabelling it: `tool` always meant a
solver here, but `runtime` was used for a weights shard, for a harness
`runtime.json` and for the epfl6 solver, so nothing can resolve it without
making the same mistake again. Three version records under
`artifacts/dsh-instruction-path/run/objects/versions.jsonl` are written that
way and are no longer loadable; they are kept as the historical record of runs
that happened, and `scripts/dsh_instruction_path.py` regenerates that path
with the current roles.

### Identity is not a whole-tree byte hash

Weights are tens of GB, and a real checkpoint directory on this deployment's
shared storage (`models/qwen3-14b-answerfact-step2000`, under the path the site
profile names) holds three 14 GB `*.safetensors.corrupt` shards beside the good
ones. A whole-tree hash makes that directory unusable and costs 40+ GB of reads.

So a version is **a reference to where the object already lives plus a per-part
digest manifest** — never a copy. `ObjectDeclaration.scan(root)` opens only the
locations the declaration names: a file sitting next to a declared part is not
part of the object and is never read. `VersionManifest.manifest_digest` (a
sha256 over the canonical manifest) is the identity.

Per-part digests are bounded by `DigestMode`:

| mode | reads | for |
| --- | --- | --- |
| `bytes` | the whole part | text-sized parts (default under 64 MiB) |
| `sampled` | size + 1 MiB head + 1 MiB tail | large parts (default at or above `LARGE_PART_BYTES`) |
| `stat` | nothing | a part whose mtime is trustworthy |

A 14 GB shard therefore costs two reads, not 14 GB. A `sampled` digest is a
change *detector*, not a cryptographic commitment to the bytes: two shards that
differ only in the middle collide. That is the deliberate trade, and a part that
needs the stronger guarantee declares `digest_mode="bytes"`.

### Version control

`VersionLedger` is two append-only logs under one root: `versions.jsonl` (order
and derivation) and `results.jsonl` (what each version later obtained).
Append-only because a ledger a later round can rewrite answers no question
about an earlier one.

* order: `sequence`, and the id `"<object_id>@v0000"`
* derivation: `parent` (defaults to the object's previous version), plus
  `reverts` for an undo; `lineage()` returns the root-first chain and
  `children()` the forward edges, which is the branch tree DarwinX /
  ModularRSI / Arbor need
* retrieval: `get(version_id)`, then `locate()` for where each part is and
  `verify()` for whether it is still the recorded bytes. Retrieval of a
  tens-of-GB object is locating and confirming it, not copying it.

No new trigger point: the round boundary already commits, so
`commit_boundary()` is called at that existing moment.

### Traceability

`add(..., produced_by=...)` **requires** a step reference and refuses an empty
one: a version nobody can attribute to a step is the exact hole this feature
closes. `record_result()` binds a result to the version that obtained it, and
`trace()` returns both directions at once.

`produced_by` is a string today (`"round/2/change/0"`). Feature two's step
identity renders into that string; until it lands, the round boundary is the
only step that can be named, which is why the feature-two work is what makes
traceability complete rather than partial. The known instance: the ai4ai
two-layer arm's 0.8672 fell *inside* round 2, and round 2 never closed, so no
step could record it.

## Two rules stated in code

* **A candidate always executes whole.** `execution_scope()` returns every part
  of the declaration whatever changed. It accepts `changed` and deliberately
  ignores it (except to refuse a part name the declaration does not know),
  because a partial execution makes two scores incomparable.
* **Narrowing only.** `narrowed_to()` intersects the mutable set; there is no
  widening counterpart. Who may widen is `multivac_rsi.declarations`' question, not
  this module's.

## What this closes, and what it does not

`undeclared_changes(declaration, before, after)` is the pre-evaluation check:
parts that moved although the declaration does not allow it. That is what makes
"the algorithm declares its own mutable surface" safe to expose — together with
the precedence order, without which an algorithm would simply declare
everything mutable.

A version record carries its own declaration, so a version is replayable from
itself. `launch_inputs.json` is new, so runs that predate it cannot be replayed
from the run directory; this does not retrofit those runs, it stops the hole
recurring.

Not done here: nothing in the run loop calls this module yet. It is the
contract plus its ledger; wiring the round boundary to `commit_boundary()` is a
separate change against the layer algorithm and the runner.
