"""The library catalog is only worth having if a claim in it costs something."""
import importlib
import json
from pathlib import Path
import re

import pytest
from multivac_rsi import library_catalog
from multivac_rsi.eval_config import OPEN_SOURCE_ADAPTERS

DOC = Path(__file__).parents[1] / "docs/LIBRARY_SUPPORT.md"
DELIVERY = Path(__file__).parents[1] / "docs/DELIVERY_STATE.md"


def test_every_entry_is_shaped_the_same():
    seen = set()
    for item in library_catalog.CATALOG:
        assert item.role in library_catalog.ROLES, item
        assert item.status in library_catalog.STATUSES, item
        assert item.id and item.id == item.id.lower().replace("-", "_"), item
        assert item.project and item.purpose, item
        assert item.id not in seen, "duplicate id " + item.id
        seen.add(item.id)


@pytest.mark.parametrize("item", library_catalog.proven(), ids=lambda item: item.id)
def test_a_status_that_claims_code_names_code_that_resolves(item):
    """Two entry points in the table this replaces named modules that did not
    exist, because nothing read them. Resolve them instead."""
    assert item.entrypoint, item.id + " claims " + item.status + " with no entry point"
    if item.entrypoint.startswith(library_catalog.TASK_PACKAGE_PREFIX):
        return
    assert library_catalog.resolve_entrypoint(item) is not None, item.entrypoint


def test_a_catalog_row_names_a_plugin_by_its_registration_not_by_its_module():
    """Every evaluation is a plugin's, so the catalog -- which is core code --
    may not say where a plugin's code lives. A row naming a plugin names the
    registration (`registered:<group>:<name>`), and that resolves through every
    installed distribution exactly as a run's selection does."""
    for item in library_catalog.CATALOG:
        value = item.entrypoint
        if not value or value.startswith((library_catalog.TASK_PACKAGE_PREFIX,
                                          library_catalog.REGISTERED_PREFIX)):
            continue
        assert value.partition(".")[0] == "multivac_rsi", (item.id, value)


ALGORITHM_PACKAGE = Path(__file__).parents[1] / "examples/algorithm_packages"


def _plugins(node):
    """Every ``plugin`` selection anywhere in a loop configuration."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "plugin" and isinstance(value, str):
                yield value
            else:
                yield from _plugins(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _plugins(item)


def test_an_algorithm_entry_point_the_task_package_carries_really_resolves():
    """`task-package:` short-circuits the test above, so without this an
    algorithm row would be the one kind of claim that costs nothing.

    Neither framework is an installed distribution and neither will be on this
    path: their operators are files under `examples/algorithm_packages/`, named
    by the committed configurations and loaded through `plugin_reference`'s
    `package:` directory form. So resolve them the way a run does -- out of the
    configurations rather than out of a list written here, which is what makes
    this fail if a configuration is renamed out from under the catalog -- and
    then require that each algorithm row's own entry point is one of them."""
    from multivac_rsi import plugin_reference

    selections = {}
    for config in sorted(ALGORITHM_PACKAGE.glob("*.json")):
        for selection in _plugins(json.loads(config.read_text(encoding="utf-8"))):
            selections.setdefault(selection.partition("=")[2].strip(), selection)
    assert len(selections) >= 12, sorted(selections)
    for value, selection in sorted(selections.items()):
        # One call each: resolve() refuses a group that selects one name twice,
        # and two recipes legitimately name the same operator.
        entry, = plugin_reference.resolve("multivac_rsi.loop_operations", [selection],
                                          package_root=ALGORITHM_PACKAGE)
        assert callable(entry.load()), value

    for item in library_catalog.catalog("algorithm"):
        if item.entrypoint.startswith(library_catalog.REGISTERED_PREFIX):
            assert library_catalog.resolve_entrypoint(item) is not None, item.id
            continue
        assert item.entrypoint.startswith(library_catalog.TASK_PACKAGE_PREFIX), item.id
        named = item.entrypoint[len(library_catalog.TASK_PACKAGE_PREFIX):]
        assert named in selections, \
            item.id + " names " + named + " and no configuration under " \
            + ALGORITHM_PACKAGE.name + " selects it"


#: Built-in adapter names the platform owns rather than names of upstream
#: libraries, so there is nothing for them to be a row about.
PLATFORM_OWN_ADAPTERS = ("python_method", "pinned_program")


def test_every_built_in_adapter_has_a_catalog_row():
    """The test above runs one way only, from a row to the code it claims, and
    the other way is where this has already gone wrong: `rsibench-gpqa-harness`
    is a registered entry point with no row at all, so nothing in this catalog
    says it exists. Hold the other direction for the two registries a run
    configuration selects a library by name out of."""
    from multivac_rsi.inference_runtime import default_inference_registry
    from multivac_rsi.training_runtime import default_training_registry

    rows = {item.id: item for item in library_catalog.CATALOG}
    for role, kind, registry in (("train", "training", default_training_registry()),
                                 ("infer", "inference", default_inference_registry())):
        for name in registry.names(kind):
            if name in PLATFORM_OWN_ADAPTERS:
                continue
            assert name in rows, name + " is a registered " + kind + " adapter with no catalog row"
            assert rows[name].role == role, name + " is registered as " + kind
            assert rows[name].status in library_catalog.CLAIMS_CODE, \
                name + " is registered and selectable but the catalog says only " + rows[name].status


def test_the_roles_split_into_the_driven_and_the_undriven():
    """A release audit counted every row with an empty entrypoint as a missing
    adapter. For the `perf` and `base` rows that is the wrong reading, and the
    receipts had made the same one: every `not_yet` list in the pushed-image
    record carries the same "no platform adapter" line, written once and
    applied to all fifteen. So the catalog now says which roles it drives, and
    this holds that split to the role list rather than to a comment."""
    driven = set(library_catalog.DRIVEN_ROLES)
    undriven = set(library_catalog.UNDRIVEN_ROLES)
    assert driven | undriven == set(library_catalog.ROLES)
    assert not driven & undriven
    for role, reason in library_catalog.UNDRIVEN_ROLES.items():
        # A one-line reason is what left this question open to be reopened.
        assert len(reason.split()) >= 60, role


def test_an_undriven_role_claims_no_code_at_all():
    for role in library_catalog.UNDRIVEN_ROLES:
        for item in library_catalog.catalog(role):
            assert not item.entrypoint, item.id + " is " + role + " and names code"
            assert item.status not in library_catalog.CLAIMS_CODE, item.id


def test_an_entry_point_only_ever_appears_in_a_driven_role():
    assert {item.role for item in library_catalog.CATALOG if item.entrypoint} \
        <= set(library_catalog.DRIVEN_ROLES)


def test_the_mark_is_not_stretched_over_a_row_in_a_driven_role():
    """UNDRIVEN_ROLES is keyed by role, so the mark can only mean "this role is
    not driven". A row in a driven role that correctly had no adapter would be a
    different shape and would need a per-row field; marking one with this would
    claim something the mapping cannot support.

    The shape was looked for rather than assumed absent. `tensorrt_llm`, `tgi`
    and `triton_server` are `infer` rows at `descriptor_only`, and each was
    tested against the question `fsdp` answers -- is this an obtainable artifact
    at all. All three are published artifacts, so all three wait for something
    and none of them is marked."""
    for item in library_catalog.CATALOG:
        if item.role in library_catalog.DRIVEN_ROLES:
            assert library_catalog.NO_ADAPTER_MARK not in item.notes, \
                item.id + " is in the driven role " + item.role + " and carries the undriven mark"


def test_every_undriven_row_says_so_in_its_own_note():
    """The reason lives once, in UNDRIVEN_ROLES. But a reader meets a row
    before it meets the role, and the row is what the document prints, so each
    one carries the mark that distinguishes "correctly none" from "nobody has
    got to it yet"."""
    for role in library_catalog.UNDRIVEN_ROLES:
        for item in library_catalog.catalog(role):
            assert library_catalog.NO_ADAPTER_MARK in item.notes, \
                item.id + " has no adapter and does not say whether that is settled or pending"


def test_nothing_unproven_pretends_to_have_an_entry_point():
    for item in library_catalog.CATALOG:
        if item.status not in library_catalog.CLAIMS_CODE:
            assert not item.entrypoint, item.id + " names code but is only " + item.status


def test_the_user_selected_libraries_are_all_present():
    """The table the platform owner chose to cover, by role and count."""
    expected = {
        "train": {"llamafactory", "ms_swift", "axolotl", "unsloth", "trl", "verl", "dare",
                  "openrlhf", "roll", "slime", "nemo_rl", "megatron_lm", "litgpt"},
        "infer": {"vllm_batch", "sglang", "tensorrt_llm", "lmdeploy", "llama_cpp", "mlx_lm",
                  "ollama", "triton_server", "ray_serve", "tgi"},
        "perf": {"guidellm", "genai_perf"},
        "base": {"pytorch", "transformers", "peft", "accelerate", "deepspeed", "fsdp"},
        # The two frameworks the improvement algorithms were taken from. Before
        # `algorithm` existed they fitted no role, so neither could be entered
        # at all: they train nothing and serve nothing, and filing a source of
        # hill_climb and OPRO under `train` would have been a false claim about
        # what it is. The set stays closed -- this is still a chosen table.
        "algorithm": {"rsihub", "flashrsi", "gepa"},
    }
    upstream_eval = {"lm_eval_harness", "opencompass", "evalscope", "lighteval", "inspect_ai",
                     "vlmevalkit", "lmms_eval", "harbor", "ragas", "deepeval", "promptfoo"}
    for role, ids in expected.items():
        assert {item.id for item in library_catalog.catalog(role)} == ids, role
    assert upstream_eval <= {item.id for item in library_catalog.catalog("eval")}


def test_the_evaluation_adapter_descriptors_take_their_status_from_the_catalog():
    """One source for how far a library has been taken, not two."""
    for descriptor in OPEN_SOURCE_ADAPTERS:
        item = library_catalog.entry(descriptor.id)
        assert item.role == "eval", descriptor.id
        assert descriptor.status == item.status, descriptor.id
        assert descriptor.host_entrypoint == item.entrypoint, descriptor.id
        assert descriptor.project == item.project, descriptor.id


def test_no_catalog_field_carries_a_pipe():
    """A pipe in a catalog field silently drops its row out of the document.

    docs/LIBRARY_SUPPORT.md renders project, purpose and notes into markdown
    table cells, and the test below parses that table with a `[^|]*` cell
    pattern. So one `|` anywhere in those fields does not corrupt the row --
    it makes the row stop matching, the id disappears from the parsed set, and
    the failure arrives as "extra items in the right set" pointing at the
    catalog rather than at the character that caused it.

    This is the constraint stated directly, because that is a long way from
    the symptom. Writing a library's own syntax that happens to contain a pipe
    (a task name joined to a fewshot count, an alternation in a metric key) is
    the natural way to hit it.
    """
    for item in library_catalog.CATALOG:
        for name, value in (("project", item.project), ("purpose", item.purpose),
                            ("notes", item.notes)):
            assert "|" not in (value or ""), f"{item.id}.{name} contains a pipe"


def test_the_document_and_the_catalog_say_the_same_thing():
    """A matrix in prose drifts from a matrix in code unless something checks.

    Comparing ids alone was not enough: six rows kept a status the catalog had
    already moved past, and nothing failed."""
    text = DOC.read_text(encoding="utf-8")
    # Only the five-column entry rows; the status glossary above them is
    # also a table whose first column is in backticks.
    rows = {match.group(1): match for match in re.finditer(
        r"^\| `([a-z0-9_]+)` \| ([^|]*) \| ([^|]*) \| `([a-z_]+)` \| ([^|]*)\|$",
        text, flags=re.MULTILINE)}
    assert set(rows) == {item.id for item in library_catalog.CATALOG}, \
        sorted(set(rows) ^ {item.id for item in library_catalog.CATALOG})
    for item in library_catalog.CATALOG:
        row = rows[item.id]
        assert row.group(2).strip() == item.project, item.id
        assert row.group(3).strip() == item.purpose, item.id
        assert row.group(4) == item.status, \
            item.id + " is " + item.status + " in the catalog and " + row.group(4) + " in the document"
        assert row.group(5).strip() == (item.notes or "").strip(), item.id
    for status in library_catalog.STATUSES:
        assert status in text, status


def test_counts_a_reader_will_quote():
    assert len(library_catalog.CATALOG) == 57
    assert len(library_catalog.proven()) == 50


LOCKS = Path(__file__).parents[1] / "docs/evidence/2026-10-31-library-locks.json"
MIRRORED = Path(__file__).parents[1] / "docs/evidence/2026-11-04-mirrored-images.json"


def test_a_locked_library_has_the_lock_it_claims():
    """`library_locked` costs the same as any other claim: a record naming the
    base image it was resolved against, how many wheels the lock hashes, and
    what the library actually produced."""
    record = json.loads(LOCKS.read_text(encoding="utf-8"))
    evidence = {item["id"]: item for item in record["libraries"]}
    for item in library_catalog.CATALOG:
        if item.status != "library_locked":
            continue
        assert item.id in evidence, item.id + " claims a lock with no record in " + LOCKS.name
        entry = evidence[item.id]
        assert entry["status"] == item.status, item.id
        assert entry["version"] and entry["version"] in item.notes, item.id
        assert "@sha256:" in entry["base_image"], item.id
        assert entry["locked_wheels"] > 0 and len(entry["requirements_sha256"]) == 64, item.id
        assert entry["not_yet"], item.id + " claims a lock without saying what is still missing"


def test_a_mirrored_image_claims_a_mirror_and_not_a_lock():
    """A mirror is somebody else's published image copied into a registry this
    cluster can pull from. It establishes that the digest carries those exact
    package versions, and nothing about whether the image could be rebuilt, so
    the record must not carry the fields a lock earns."""
    record = json.loads((MIRRORED).read_text(encoding="utf-8"))
    # The record is evidence from 2026-11-04 and is not rewritten: it carries the
    # identifier as it was spelled then, and is read the way stored data is.
    from multivac_rsi import legacy_identifiers
    assert legacy_identifiers.current(record["schema_version"]) == "multivac_rsi.mirrored_images.v1"
    assert record["images"], "an evidence file with no evidence in it"
    for entry in record["images"]:
        item = library_catalog.entry(entry["library"])
        assert entry["role"] == item.role and entry["project"] == item.project, item.id
        # Both digests: the one a lease can use, and where it came from.
        assert entry["image"].startswith("registry.example/"), item.id
        assert "@sha256:" in entry["image"] and "@sha256:" in entry["mirrored_from"], item.id
        assert entry["image"].split("@")[1] != entry["mirrored_from"].split("@")[1], (
            item.id + ": a mirror that kept the source digest would be the source image")
        assert entry["version_package"] in entry["packages"], item.id
        assert entry["established"] and entry["not_yet"], item.id
        for field in ("locked_wheels", "requirements_sha256", "wheel_sha256"):
            assert field not in entry, item.id + " claims " + field + " from a mirror"
        # The row has to name the digest a lease is handed, or a reader cannot
        # tell which of the two the platform actually runs.
        assert entry["image"].split("@sha256:")[1] in item.notes, item.id


def test_a_pushed_image_is_not_still_listed_as_missing():
    """A `not_yet` line is a claim about what is missing, and it expires.

    Fifteen records still said "no image pushed, so no digest-pinned receipt and
    no image_prepared" after every one of those images had been built, pushed
    and probed, and after the catalog had moved the rows to image_prepared on
    the strength of it. Nothing read the two documents against each other, so
    the backlog looked one step further from done than it was."""
    record = json.loads(LOCKS.read_text(encoding="utf-8"))
    pushed = {identifier for identifier, item in image_receipts().items() if item.get("image")}
    stale = sorted(entry["id"] for entry in record["libraries"]
                   if entry["id"] in pushed
                   and any("no image pushed" in line for line in entry["not_yet"]))
    assert not stale, "these have a pushed image and still say they have none: " + ", ".join(stale)


def test_the_document_does_not_repeat_the_receipts_blanket_adapter_claim():
    """One `not_yet` line was written once and applied to every image record.

    `docs/evidence/2026-10-31-framework-images-pushed.json` gives all seventeen
    of its image records the same "no platform adapter: no entry point, so a
    run configuration cannot select it by name", and its own
    `read_carefully.an_image_is_not_an_adapter` states it for every record at
    once. That was true on 2026-10-31 and it is not a current statement about
    the catalog; repeating it as one is what made a library-coverage audit
    wrong for several rows. The receipt is evidence and is never rewritten, so
    the burden falls on `docs/DELIVERY_STATE.md`, which has to state how many
    of those rows have since gained adapter code -- and this test re-derives
    both numbers so the sentence cannot go stale again.
    """
    record = json.loads(IMAGES.read_text(encoding="utf-8"))
    blanket = [item["id"] for item in record["images"]
               if any("no platform adapter" in line for line in item.get("not_yet", ()))]
    assert blanket, "the receipt no longer carries that line; this test has lost its subject"
    with_code = [i for i in blanket
                 if library_catalog.entry(i).status in library_catalog.CLAIMS_CODE]
    delivery = DELIVERY.read_text(encoding="utf-8")
    assert f"这 {len(blanket)} 条里有 **{len(with_code)}** 条已经拿到适配器代码" in delivery, (
        f"{len(blanket)} records carry the blanket line and {len(with_code)} of them "
        f"({sorted(with_code)}) now claim adapter code; DELIVERY_STATE.md says otherwise")
    assert f"**{len(blanket) - len(with_code)}** 条还没有" in delivery


def test_the_lock_record_only_describes_catalogued_libraries():
    record = json.loads(LOCKS.read_text(encoding="utf-8"))
    for item in record["libraries"]:
        assert library_catalog.STATUSES.index(item["status"]) \
            <= library_catalog.STATUSES.index(library_catalog.entry(item["id"]).status), item["id"]


#: A status that means the library has been taken as far as this machine can.
SETTLED = ("implemented", "smoke_verified", "image_prepared")


def test_every_unfinished_library_says_what_it_is_waiting_for():
    """The rows at descriptor_only or library_locked read as one backlog.
    They are several different problems, and only one of them is work, so the
    document groups them and this holds the grouping to the catalog: a row that
    is neither settled nor in a group fails here rather than going unnoticed,
    and a group that misstates how many it lists fails too."""
    text = DOC.read_text(encoding="utf-8")
    section = text.partition("## 剩下的在等什么")[2].partition("## 状态的含义")[0]
    assert section.strip(), "the document does not say what the unfinished rows wait for"
    grouped = set(re.findall(r"`([a-z0-9_]+)`", section))
    unfinished = {item.id for item in library_catalog.CATALOG if item.status not in SETTLED}
    # The prose names statuses and paths too; only catalog ids have to match.
    grouped &= {item.id for item in library_catalog.CATALOG}
    assert grouped == unfinished, sorted(grouped ^ unfinished)
    groups = re.findall(r"^### (.+?)（(\d+) 项）\n(.*?)(?=^### |\Z)", section,
                        flags=re.MULTILINE | re.DOTALL)
    assert groups, section
    # Counting the headings is not the point; each one stating how many it
    # really lists is. A group that empties is deleted rather than left at zero,
    # which is what happened to the twelve that were waiting for one image push.
    for title, count, body in groups:
        listed = set(re.findall(r"`([a-z0-9_]+)`", body)) & {
            item.id for item in library_catalog.CATALOG}
        assert int(count) == len(listed), (title, count, sorted(listed))
    assert sum(int(count) for _title, count, _body in groups) == len(unfinished)


def test_a_settled_library_is_not_also_listed_as_waiting():
    text = DOC.read_text(encoding="utf-8")
    section = text.partition("## 剩下的在等什么")[2].partition("## 状态的含义")[0]
    grouped = set(re.findall(r"`([a-z0-9_]+)`", section))
    for item in library_catalog.CATALOG:
        if item.status in SETTLED:
            assert item.id not in grouped, item.id + " is " + item.status + " and still listed as waiting"


#: Every framework-image receipt record. One file per push batch, because a
#: record is written when a batch is pushed and is never rewritten after.
IMAGE_RECORDS = tuple(Path(__file__).parents[1] / name for name in (
    "docs/evidence/2026-10-31-framework-images-pushed.json",
    "docs/evidence/2026-11-04-training-images-pushed.json",
    "docs/evidence/2026-11-11-npm-images-pushed.json"))
#: The first of them, for the two tests that quote a path in their message.
IMAGES = IMAGE_RECORDS[0]


def image_receipts():
    """Every receipt across the records, keyed by library id."""
    receipts = {}
    for path in IMAGE_RECORDS:
        for item in json.loads(path.read_text(encoding="utf-8"))["images"]:
            assert item["id"] not in receipts, \
                item["id"] + " has a receipt in two records"
            receipts[item["id"]] = item
    return receipts

#: The two base components the pinned ROLL base already carries, rather than a
#: preparation of their own, so there is no receipt of this kind for them.
FROM_THE_ROLL_BASE = ("pytorch", "transformers")


def test_an_image_prepared_library_has_the_receipt_it_claims():
    """`image_prepared` costs what every other claim costs.

    It means a digest-pinned image really carries the library, and `prepare`
    proves that by reading every configured distribution version back out of
    the pushed image and refusing the image if one differs. So the record has
    to name the digest it read them from -- and what is still missing, because
    carrying a library is not running it.

    A receipt outlives the rung it was written at. An entry that goes further
    was still prepared, so the receipt stays and keeps saying `image_prepared`;
    what it may never do is claim a rung the entry has not reached, which is
    how a stale or invented receipt shows up."""
    evidence = image_receipts()
    prepared = {item.id for item in library_catalog.CATALOG
                if item.status == "image_prepared"} - set(FROM_THE_ROLL_BASE)
    assert prepared <= set(evidence), sorted(prepared - set(evidence))
    for identifier, item in evidence.items():
        entry = library_catalog.entry(identifier)
        assert library_catalog.STATUSES.index(item["status"]) \
            <= library_catalog.STATUSES.index(entry.status), identifier
        assert item["version"] and item["version"] in entry.notes, identifier
        assert item["distribution"] in item["probed_packages"], identifier
        assert item["probed_packages"][item["distribution"]] == item["version"], identifier
        assert re.fullmatch(r"[\w./-]+@sha256:[0-9a-f]{64}", item["image"]), identifier
        assert "@sha256:" in item["base_image"], identifier
        # What was pinned, in whichever packaging the library really has. An
        # npm lockfile is the same claim as a hash-complete pip lock -- `npm
        # ci` installs exactly the locked tree and verifies every integrity
        # hash -- so it is recorded in its own fields rather than squeezed
        # into the wheel ones.
        if item.get("lock") == "npm":
            assert item["locked_packages"] > 0, identifier
            assert len(item["lock_sha256"]) == 64, identifier
        else:
            assert item["locked_wheels"] > 0, identifier
            assert len(item["requirements_sha256"]) == 64, identifier
        assert item["not_yet"], identifier + " claims an image without saying what is missing"


def test_the_image_record_names_no_registry_of_its_own():
    """A real receipt's image is a digest in this deployment's own registry, and
    that repository is a site value, so only the sanitised form is committed --
    the digest itself is content and stays real."""
    for path in IMAGE_RECORDS:
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["images"], path.name + " claims no images at all"
        for item in record["images"]:
            assert item["image"].startswith("registry.example/"), item["id"]
