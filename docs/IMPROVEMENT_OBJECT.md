# The improvement object: declaration, version control, traceability

`src/rsiplat/improvement_object.py`. Tests: `tests/test_improvement_object.py`.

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
    ),
)
```

`ObjectKind` is `harness | data | weights | operator | loop`. **`loop` is a
kind** because a layer is one whole three-block cycle whose improvement object
is the cycle below it; a `loop` declaration must name that lower object
(`inner_object_id`), so layering is a declaration rather than a separate
mechanism. Three layers is two nestings.

`PartRole` is FlashRSI's five — `prompt`, `skill`, `tool`, `runtime`, `config`
— and not something invented here, because an algorithm declares its observe
and edit scope by role and divergent role names make other people's algorithms
unregisterable. They are **part** roles and are unrelated to
`rsiplat.spec.Role`, which is an execution sandbox role (AGENT/TRAIN/INFER/
ENV/WORKER). `role_of()` maps the loose `changed_surface` strings onto the five
so an existing submission can be read as a role without migrating every task
package at once.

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
  widening counterpart. Who may widen is `rsiplat.declarations`' question, not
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
