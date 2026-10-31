"""The library catalog is only worth having if a claim in it costs something."""
import importlib
import json
from pathlib import Path
import re

import pytest
from rsiplat import library_catalog
from rsiplat.eval_config import OPEN_SOURCE_ADAPTERS

DOC = Path(__file__).parents[1] / "docs/LIBRARY_SUPPORT.md"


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
    module, _, attribute = item.entrypoint.partition(":")
    loaded = importlib.import_module(module)
    if attribute:
        assert hasattr(loaded, attribute), item.entrypoint + " has no " + attribute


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
    assert len(library_catalog.CATALOG) == 53
    assert len(library_catalog.proven()) == 12


LOCKS = Path(__file__).parents[1] / "docs/evidence/2026-10-31-library-locks.json"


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


def test_the_lock_record_only_describes_catalogued_libraries():
    record = json.loads(LOCKS.read_text(encoding="utf-8"))
    for item in record["libraries"]:
        assert library_catalog.entry(item["id"]).status == item["status"], item["id"]


#: A status that means the library has been taken as far as this machine can.
SETTLED = ("implemented", "smoke_verified", "image_prepared")


def test_every_unfinished_library_says_what_it_is_waiting_for():
    """Thirty-nine rows at descriptor_only or library_locked read as one backlog.
    They are four different problems, and only one of them is work, so the
    document groups them and this holds the grouping to the catalog: a row that
    is neither settled nor in a group fails here rather than going unnoticed."""
    text = DOC.read_text(encoding="utf-8")
    section = text.partition("## 剩下的在等什么")[2].partition("## 状态的含义")[0]
    assert section.strip(), "the document does not say what the unfinished rows wait for"
    grouped = set(re.findall(r"`([a-z0-9_]+)`", section))
    unfinished = {item.id for item in library_catalog.CATALOG if item.status not in SETTLED}
    # The prose names statuses and paths too; only catalog ids have to match.
    grouped &= {item.id for item in library_catalog.CATALOG}
    assert grouped == unfinished, sorted(grouped ^ unfinished)
    headings = re.findall(r"^### (.+)（(\d+) 项）$", section, flags=re.MULTILINE)
    assert len(headings) == 4, headings
    assert sum(int(count) for _title, count in headings) == len(unfinished)


def test_a_settled_library_is_not_also_listed_as_waiting():
    text = DOC.read_text(encoding="utf-8")
    section = text.partition("## 剩下的在等什么")[2].partition("## 状态的含义")[0]
    grouped = set(re.findall(r"`([a-z0-9_]+)`", section))
    for item in library_catalog.CATALOG:
        if item.status in SETTLED:
            assert item.id not in grouped, item.id + " is " + item.status + " and still listed as waiting"
