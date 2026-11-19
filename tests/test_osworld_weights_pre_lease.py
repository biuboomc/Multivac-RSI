"""What the OSWorld weights scorer must refuse before it holds a card.

A serving round costs 8.3 minutes of card time before it scores anything --
288.5s to copy the 52 GB base checkpoint into the lease and 210s for vLLM to
come up (measured on one H200, 2026-11-19). So every refusal that can be
decided from the inputs has to happen before ``request_deploy``, not after.

These are the first unit tests of this scorer; it had none.
"""
import importlib
import json
from pathlib import Path

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


weights_evaluation = _module("weights_evaluation")
target_serving = _module("target_serving")


class RecordingHost:
    """A Host that records what was asked of it and never leases anything.

    ``request_deploy`` raising is the point: a test asserts what happened
    *before* the card, so the card must never be handed out.
    """

    def __init__(self):
        self.calls: list[str] = []

    def request_deploy(self, *args, **kwargs):
        self.calls.append("request_deploy")
        raise AssertionError("a card was leased; the refusal should have come first")

    def host_compute(self):
        self.calls.append("host_compute")
        return self

    def trajectory_journal(self):
        raise AssertionError("journalled before the lease")


def serve_settings(**fields):
    base = {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 4096,
            "served_model": "osworld-target", "gpu": 1}
    return target_serving.ServeSettings(**{**base, **fields})


def full_checkpoint(path: Path) -> Path:
    """What ``weights_form`` accepts as a full base checkpoint."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return path


def adapter_dir(path: Path, rank: int) -> Path:
    """What ``weights_form`` reads a PEFT adapter's rank out of."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank,
        "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "base"}), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"adapter")
    return path


def test_an_adapter_rank_vllm_cannot_allocate_is_refused_before_the_lease(tmp_path):
    """vLLM allocates LoRA slots from a fixed set ending at 512.

    Before this check the refusal came from ``serve_argv``, after the card was
    held and the 52 GB base had been copied into the lease.
    """
    host = RecordingHost()
    base = full_checkpoint(tmp_path / "base")
    adapter = adapter_dir(tmp_path / "adapter", rank=1024)
    with pytest.raises(ValueError, match="exceeds the ranks vLLM allocates"):
        with target_serving.served_target(host, serve_settings(), base, adapter=adapter):
            pass
    assert "request_deploy" not in host.calls, "the rank was checked after the card was leased"


def test_a_rank_vllm_can_allocate_gets_as_far_as_asking_for_a_card(tmp_path):
    """The negative test above only means something if the positive one passes."""
    host = RecordingHost()
    base = full_checkpoint(tmp_path / "base")
    adapter = adapter_dir(tmp_path / "adapter", rank=8)
    with pytest.raises(AssertionError, match="a card was leased"):
        with target_serving.served_target(host, serve_settings(), base, adapter=adapter):
            pass
    assert "request_deploy" in host.calls


def test_an_adapter_wider_than_the_configured_slot_is_refused_before_the_lease(tmp_path):
    """A legal rank is not the same as a rank this server has room for.

    ``serve.max_lora_rank`` is the slot size the server is started with, and
    vLLM refuses an adapter wider than it -- after the card is held and the
    52 GB base is in place. Rank 32 is a rank vLLM allocates, so the earlier
    check passes it; only the comparison with the configured slot catches it.
    """
    host = RecordingHost()
    base = full_checkpoint(tmp_path / "base")
    adapter = adapter_dir(tmp_path / "adapter", rank=32)
    settings = serve_settings(max_lora_rank=8)
    with pytest.raises(ValueError, match="cannot be served under serve.max_lora_rank"):
        with target_serving.served_target(host, settings, base, adapter=adapter):
            pass
    assert "request_deploy" not in host.calls


def test_an_adapter_that_fits_the_configured_slot_gets_as_far_as_the_card(tmp_path):
    host = RecordingHost()
    base = full_checkpoint(tmp_path / "base")
    adapter = adapter_dir(tmp_path / "adapter", rank=8)
    with pytest.raises(AssertionError, match="a card was leased"):
        with target_serving.served_target(host, serve_settings(max_lora_rank=8), base,
                                          adapter=adapter):
            pass
    assert "request_deploy" in host.calls


def test_a_narrower_adapter_than_the_slot_is_allowed(tmp_path):
    """The slot may be wider than the adapter; vLLM only refuses the other way."""
    host = RecordingHost()
    base = full_checkpoint(tmp_path / "base")
    adapter = adapter_dir(tmp_path / "adapter", rank=8)
    with pytest.raises(AssertionError, match="a card was leased"):
        with target_serving.served_target(host, serve_settings(max_lora_rank=16), base,
                                          adapter=adapter):
            pass


def scorer(tmp_path, *, authorizer=None, base=None, host=None):
    # ``upstream_git_commit`` is the key ``TaskSets.upstream_commit`` reads;
    # the other spelling sat here unread, so a test that asked for it would
    # have raised KeyError rather than failing on the value.
    task_sets = target_serving.TaskSets({"gate": {"selection": (), "sha256": "a" * 64,
                                                  "upstream_git_commit": "b" * 40}}, gate="gate")
    harness = tmp_path / "harness"
    harness.mkdir(parents=True, exist_ok=True)
    (harness / "AGENTS.md").write_text("Observe before acting.\n", encoding="utf-8")
    return weights_evaluation.OsWorldWeightsScorer(
        host or RecordingHost(), source_root=tmp_path, task_sets=task_sets,
        settings=object(), serve=serve_settings(), driver={"model": "osworld-target"},
        driver_transport={}, harness_path=harness,
        base_model=base or full_checkpoint(tmp_path / "base"),
        candidate_authorizer=authorizer)


def reach_the_base_comparison(one):
    """Skip the input checks that sit between the authorizer and the base.

    ``__call__`` validates the pinned task sets and the fixed harness, and
    reads the split's task list, before it decides which base an adapter arm is
    served over. Those checks need a real OSWorld source tree. The claim under
    test is that the base comparison happens *before a card is leased*, not
    that it happens first, so they are stood down here and the lease is what
    the assertions watch.
    """
    one._assert_inputs_unchanged = lambda split: None
    one.task_sets.of = lambda split: ()
    one.container_host = object()


def test_a_candidate_is_authorized_before_a_card_is_asked_for(tmp_path):
    """The authorizer is the provenance check; it decides before the card."""
    asked: list[object] = []

    def authorizer(provenance, path):
        asked.append((provenance, Path(path)))
        raise ValueError("no completed training job produced this checkpoint")

    host = RecordingHost()
    one = scorer(tmp_path, authorizer=authorizer, host=host)
    one.baseline_reference = one.base_model
    candidate = adapter_dir(tmp_path / "candidate", rank=8)
    with pytest.raises(ValueError, match="no completed training job"):
        one(candidate, baseline=False, run_dir=tmp_path / "run", split="gate",
            provenance={"job": "round-1"})
    assert len(asked) == 1 and asked[0][0] == {"job": "round-1"}
    assert host.calls == [], "a card was leased for a candidate with no provenance"


def test_a_candidate_without_an_authorizer_is_refused_rather_than_trusted(tmp_path):
    host = RecordingHost()
    one = scorer(tmp_path, authorizer=None, host=host)
    candidate = adapter_dir(tmp_path / "candidate", rank=8)
    with pytest.raises(ValueError, match="requires the run's training provenance"):
        one(candidate, baseline=False, run_dir=tmp_path / "run", split="gate")
    assert host.calls == []


def test_the_reference_arm_needs_the_base_the_run_bound(tmp_path):
    """baseline=True scores the Host-bound base, and nothing else."""
    host = RecordingHost()
    one = scorer(tmp_path, host=host)
    other = full_checkpoint(tmp_path / "other")
    with pytest.raises(ValueError, match="must be the Host-bound OSWorld base-model reference"):
        one(other, baseline=True, run_dir=tmp_path / "run", split="gate")
    assert host.calls == []
    # ... and with nothing bound at all, the same refusal, not a silent pass.
    one.baseline_reference = None
    with pytest.raises(ValueError, match="must be the Host-bound OSWorld base-model reference"):
        one(one.base_model, baseline=True, run_dir=tmp_path / "run", split="gate")
    assert host.calls == []


def test_an_adapter_arm_refuses_a_bound_base_that_is_not_the_configured_one(tmp_path):
    """Both arms must be the same bytes, or the comparison means nothing."""
    host = RecordingHost()
    configured = full_checkpoint(tmp_path / "base")
    one = scorer(tmp_path, authorizer=lambda provenance, path: None, base=configured, host=host)
    bound = full_checkpoint(tmp_path / "bound")
    (bound / "model-00001-of-00001.safetensors").write_bytes(b"different weights")
    one.baseline_reference = bound
    reach_the_base_comparison(one)
    candidate = adapter_dir(tmp_path / "candidate", rank=8)
    with pytest.raises(ValueError, match="different bytes"):
        one(candidate, baseline=False, run_dir=tmp_path / "run", split="gate",
            provenance={"job": "round-1"})
    assert host.calls == [], "a card was leased before the two bases were compared"


def test_an_adapter_arm_needs_some_bound_base_to_serve_over(tmp_path):
    host = RecordingHost()
    one = scorer(tmp_path, authorizer=lambda provenance, path: None, host=host)
    one.baseline_reference = None
    reach_the_base_comparison(one)
    candidate = adapter_dir(tmp_path / "candidate", rank=8)
    with pytest.raises(ValueError, match="this run bound none"):
        one(candidate, baseline=False, run_dir=tmp_path / "run", split="gate",
            provenance={"job": "round-1"})
    assert host.calls == []


def test_a_base_checkpoint_is_digested_once_a_run(tmp_path):
    """payload_digest reads every byte, and a real base is 52 GB."""
    one = scorer(tmp_path)
    reads: list[Path] = []
    real = one.candidate_digest

    def counting(path):
        reads.append(Path(path))
        return real(path)

    one.candidate_digest = counting
    first = one.base_digest(one.base_model)
    again = one.base_digest(one.base_model)
    assert first == again
    assert len(reads) == 1, "the base was digested more than once in one run"
    # A tree that changed is not served from the memo.
    (one.base_model / "model-00001-of-00001.safetensors").write_bytes(b"weights changed")
    third = one.base_digest(one.base_model)
    assert len(reads) == 2 and third != first


def test_the_baseline_arm_digests_the_base_through_the_memo(tmp_path):
    """Through ``__call__``, which is where the memo was being walked around.

    ``base_digest`` memoises because payload_digest reads every byte and a real
    base checkpoint is 52 GB. ``__call__`` called ``candidate_digest`` directly
    on whatever it was given, so every pristine_model round recomputed it --
    the test above could not see that, because it calls ``base_digest`` itself
    and never goes through the round.
    """
    one = scorer(tmp_path)
    reads: list[Path] = []
    real = one.candidate_digest

    def counting(path):
        reads.append(Path(path))
        return real(path)

    one.candidate_digest = counting
    one.baseline_reference = one.base_model
    one._assert_inputs_unchanged = lambda split: None
    one.task_sets.of = lambda split: ()
    for _ in range(3):
        # Stops where a reference arm needs a container device, which is after
        # the digest this test counts.
        with pytest.raises(RuntimeError, match="no container device bound"):
            one(one.base_model, baseline=True, run_dir=tmp_path / "run", split="gate")
    assert len(reads) == 1, "the base was digested once per round, not once per run"


def test_a_candidate_arm_is_still_digested_every_round(tmp_path):
    """An adapter is small, and its digest is what identifies that round's candidate."""
    one = scorer(tmp_path, authorizer=lambda provenance, path: None)
    reads: list[Path] = []
    real = one.candidate_digest

    def counting(path):
        reads.append(Path(path))
        return real(path)

    one.candidate_digest = counting
    one.baseline_reference = one.base_model
    one._assert_inputs_unchanged = lambda split: None
    one.task_sets.of = lambda split: ()
    candidate = adapter_dir(tmp_path / "candidate", rank=8)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no container device bound"):
            one(candidate, baseline=False, run_dir=tmp_path / "run", split="gate",
                provenance={"job": "round-1"})
    assert len(reads) == 2
