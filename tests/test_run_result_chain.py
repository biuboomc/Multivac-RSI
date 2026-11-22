import json

from multivac_rsi.run_result import bottom_run


def _chain(run, generations, chain):
    for name in generations:
        (run / "generations" / name / "control").mkdir(parents=True)
    if chain is not None:
        path = run / "control/self_iteration/chain.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(chain))
    return run


def _entries(run, promoted):
    return [{"generation_id": f"gen{k}", "run_dir": str(run / f"generations/gen{k}"), "promoted": flag}
            for k, flag in enumerate(promoted)]


def test_a_chain_result_is_its_incumbent_not_a_rejected_last_slot(tmp_path):
    run = tmp_path / "chain"
    _chain(run, ["gen0", "gen1", "gen2", "gen3"],
           {"on_not_promoted": "continue_from_incumbent", "stop": "max_generations",
            "generations": _entries(run, [True, False, True, False]),
            "incumbent": {"run_dir": str(run / "generations/gen2"), "generation_index": 2}})
    bottom, stack = bottom_run(run)
    assert bottom == run / "generations/gen2" and stack == [run]


def test_a_moved_chain_still_finds_its_incumbent_by_name(tmp_path):
    run = _chain(tmp_path / "chain", ["gen0", "gen1"],
                 {"incumbent": {"run_dir": "/elsewhere/chain/generations/gen0", "generation_index": 1}})
    assert bottom_run(run)[0] == run / "generations/gen0"


def test_a_chain_without_a_promoted_generation_has_no_generation_result(tmp_path):
    run = tmp_path / "chain"
    _chain(run, ["gen0", "gen1"], {"generations": _entries(run, [False, False]),
                                   "incumbent": {"run_dir": None, "generation_index": 0}})
    assert bottom_run(run)[0] == run
    # Started from an external parent that is still the incumbent: not one of this chain's generations.
    other = tmp_path / "other"
    _chain(other, ["gen0"], {"incumbent": {"run_dir": str(tmp_path / "parent/generations/gen0"),
                                           "generation_index": 1}})
    assert bottom_run(other)[0] == other


def test_an_older_chain_without_an_incumbent_keeps_its_highest_generation(tmp_path):
    run = tmp_path / "chain"
    _chain(run, ["gen0", "gen1", "gen2"], {"stop": "not_promoted", "generations": _entries(run, [True, True, False])})
    assert bottom_run(run)[0] == run / "generations/gen2"
    bare = _chain(tmp_path / "bare", ["gen0", "gen1"], None)
    assert bottom_run(bare)[0] == bare / "generations/gen1"
