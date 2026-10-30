"""The library catalog is only worth having if a claim in it costs something."""
import importlib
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
    """A matrix in prose drifts from a matrix in code unless something checks."""
    text = DOC.read_text(encoding="utf-8")
    # Only the five-column entry rows; the status glossary above them is
    # also a table whose first column is in backticks.
    listed = set(re.findall(r"^\| `([a-z0-9_]+)` \| [^|]+ \| [^|]+ \| `[a-z_]+` \|",
                            text, flags=re.MULTILINE))
    assert listed == {item.id for item in library_catalog.CATALOG}, \
        sorted(listed ^ {item.id for item in library_catalog.CATALOG})
    for item in library_catalog.CATALOG:
        assert item.status in text, item.status


def test_counts_a_reader_will_quote():
    assert len(library_catalog.CATALOG) == 53
    assert len(library_catalog.proven()) == 12
