"""Harbor scored on an Agent harness with the served weights held fixed."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_harbor import harbor_harness_backend as hh
from multivac_rsi_evals_harbor.harbor_evaluation import register_harbor_evaluation

ROOT=Path(__file__).resolve().parents[1]
GEN0=ROOT/"examples/self_iteration/aime26_harness_gen0"
NONE=ROOT/"examples/self_iteration/aime26_harness_none"
FIXED={"max_tokens":4096,"temperature":1.0,"top_p":0.95,"top_k":20}
POLICY=hh.validate_policy({
    "fixed":{"scope":"target_agent","runtime":"harbor-terminus-2","voting":{"samples_per_trial":1,"rule":"single"}},
    "sampling_bounds":{"temperature":[0.0,1.5],"top_p":[0.1,1.0],"top_k":[-1,200],"max_tokens":[512,4096]},
    "tool_options":{"terminal":{"fixed":True},"max_turns":{"kwarg":"max_turns","range":[1,400]},
                    "parser":{"kwarg":"parser_name","choices":["json","xml"]}}},base_fixed=FIXED,max_context=65536)


def load(path,policy=None,*,base_fixed=None,delivery="instruction"):
    return hh.load_harness(path,POLICY if policy is None else policy,
                           base_fixed=FIXED if base_fixed is None else base_fixed,delivery=delivery)


def empty_harness(tmp_path):
    """A harness that declares only what the evaluation fixes: the control arm."""
    root=tmp_path/"none";root.mkdir(parents=True)
    (root/"harness.json").write_text(json.dumps({"schema_version":"v0","scope":"target_agent",
        "runtime":"harbor-terminus-2","voting":{"samples_per_trial":1,"rule":"single"}}))
    return root


def harness(tmp_path,**changes):
    root=tmp_path/"h";root.mkdir(parents=True)
    (root/"AGENTS.md").write_text("# Rules\nWrite the answer.\n")
    (root/"skills").mkdir()
    (root/"skills/check.md").write_text("---\nname: check\ndescription: Check once.\n---\nVerify the result.\n")
    declared={"schema_version":"v0","scope":"target_agent","runtime":"harbor-terminus-2",
              "prompt":{"agents":"AGENTS.md","skills":"skills"},"sampling":dict(FIXED),
              "voting":{"samples_per_trial":1,"rule":"single"},"tools":{"terminal":True,"max_turns":200,"parser":"json"}}
    for key,value in changes.items():
        if value is None:declared.pop(key)
        else:declared[key]=value
    (root/"harness.json").write_text(json.dumps(declared))
    return root


def test_the_shipped_gen0_harness_is_a_valid_candidate():
    applied=load(GEN0,POLICY,base_fixed=FIXED)
    assert applied["sampling"]==FIXED and applied["agent_kwargs"]=={"max_turns":200,"parser_name":"json"}
    assert (GEN0/"AGENTS.md").read_text().strip() in applied["context"] and "## Skill: aime-integer-answer" in applied["context"]


def test_the_candidates_sampling_sets_the_proxy_within_its_bounds(tmp_path):
    applied=load(harness(tmp_path,sampling={"temperature":0.6,"top_k":40}),POLICY,base_fixed=FIXED)
    assert applied["sampling"]=={"max_tokens":4096,"temperature":0.6,"top_p":0.95,"top_k":40}
    for bad,match in (({"temperature":1.9},"temperature"),({"max_tokens":8192},"max_tokens"),
                      ({"top_k":1.5},"integer"),({"seed":1},"sampling takes only")):
        with pytest.raises(ValueError,match=match):
            load(harness(tmp_path/str(len(str(bad)))/next(iter(bad)),sampling=bad),POLICY,base_fixed=FIXED)
    # A key without a bound stays the configured value.
    narrow=hh.validate_policy({"sampling_bounds":{"temperature":[0.5,1.0]}},base_fixed=FIXED)
    with pytest.raises(ValueError,match="top_p is fixed"):
        load(harness(tmp_path/"n",sampling={"top_p":0.9},voting=None,scope=None,runtime=None,tools=None),
                        narrow,base_fixed=FIXED)


def test_what_the_evaluation_would_not_apply_is_refused_not_ignored(tmp_path):
    cases=[(dict(voting={"samples_per_trial":4,"rule":"majority"}),"voting"),(dict(memory={"on":True}),"memory"),
           (dict(tools={"browser":True}),"browser"),(dict(tools={"parser":"yaml"}),"parser"),
           (dict(tools={"max_turns":1000}),"max_turns"),(dict(runtime="codex"),"runtime")]
    for index,(changes,match) in enumerate(cases):
        with pytest.raises(ValueError,match=match):
            load(harness(tmp_path/str(index),**changes),POLICY,base_fixed=FIXED)
    extra=harness(tmp_path/"extra");(extra/"notes.txt").write_text("unused")
    with pytest.raises(ValueError,match="notes.txt"):
        load(extra,POLICY,base_fixed=FIXED)
    with pytest.raises(ValueError,match="harness.json"):
        load(GEN0/"skills",POLICY,base_fixed=FIXED)


def test_template_prefix_and_suffix_place_the_context(tmp_path):
    root=harness(tmp_path,prompt={"agents":"AGENTS.md","template":"t.md","prefix":"P|","suffix":"|S"})
    (root/"skills/check.md").unlink();(root/"skills").rmdir()
    (root/"t.md").write_text("Task:\n{instruction}\n\nNotes:\n{context}")
    applied=load(root,POLICY,base_fixed=FIXED)
    assert hh.render_instruction("Find N.",applied)=="P|Task:\nFind N.\n\nNotes:\n# Rules\nWrite the answer.|S"
    plain=load(harness(tmp_path/"plain"),POLICY,base_fixed=FIXED)
    assert hh.render_instruction("Find N.",plain).endswith("\n\nFind N.") and plain["context"].startswith("# Rules")
    (root/"t.md").write_text("no placeholder")
    with pytest.raises(ValueError,match="instruction"):
        load(root,POLICY,base_fixed=FIXED)


def dataset(tmp_path):
    root=tmp_path/"ds"
    for name in ("t1","t2"):
        (root/name/"tests").mkdir(parents=True)
        (root/name/"task.toml").write_text("[agent]\ntimeout_sec = 10.0\n")
        (root/name/"instruction.md").write_text(f"Problem {name}.")
        (root/name/"tests/test.sh").write_text("exit 0\n")
    return root


def test_the_derived_dataset_changes_only_instructions_and_never_writes_the_source(tmp_path):
    source=dataset(tmp_path)
    applied=load(harness(tmp_path),POLICY,base_fixed=FIXED)
    assert hh.derive_dataset(source,tmp_path/"out",applied,task_names=["t2"])==["t2"]
    assert not (tmp_path/"out/t1").exists() and (source/"t2/instruction.md").read_text()=="Problem t2."
    assert (tmp_path/"out/t2/instruction.md").read_text().endswith("\n\nProblem t2.")
    assert (tmp_path/"out/t2/tests/test.sh").read_text()=="exit 0\n"
    with pytest.raises(ValueError,match="lacks"):
        hh.derive_dataset(source,tmp_path/"out2",applied,task_names=["t9"])


def scorer(tmp_path,delivery="instruction",**options):
    codec=tmp_path/"codec.py";codec.write_text("# codec\n")
    protocol={"served_model":"candidate","dataset":{"path":str(dataset(tmp_path)),"sha256":"0"*64},
              "agent":{"name":"terminus-2","model_name":"openai/candidate","kwargs":{"parser_name":"json","max_turns":200}},
              "environment":{"type":"brainbox","kwargs":{}},"n_attempts":4,"n_concurrent":2,
              "proxy":{"codec":str(codec),"codec_sha256":"0"*64,"max_context":65536,"max_prompt":61439,"fixed":dict(FIXED)}}
    model=tmp_path/"model";model.mkdir()
    return hh.HarborHarnessScorer(SimpleNamespace(run_dir=tmp_path/"run"),tmp_path/"ws",model=model,harness_policy=POLICY,delivery=delivery,
                                  forbidden_agent_root=tmp_path/"ws",protocol=protocol,harbor_python=sys.executable,
                                  serve={"image":"img@sha256:"+"0"*64},credential_files={},**options)


def test_one_evaluation_runs_the_harness_job_and_its_sampling_reaches_the_proxy(tmp_path):
    import multivac_rsi_evals_harbor.harbor_weights as hw
    subject=harness(tmp_path/"c",sampling={"temperature":0.7},tools={"max_turns":120,"parser":"xml"})
    s=scorer(tmp_path,proxy_placement="serving_lease")
    evidence=tmp_path/"ev";evidence.mkdir()
    variant=s._variant(evidence,subject)
    job=s.job_protocol(evidence/"records.jsonl",variant)
    assert job["dataset"]["path"]==str(evidence/"dataset") and s.protocol["dataset"]["path"]!=job["dataset"]["path"]
    assert job["agent"]["kwargs"]=={"parser_name":"xml","max_turns":120}
    assert s.protocol["agent"]["kwargs"]=={"parser_name":"json","max_turns":200}
    assert (evidence/"dataset/t1/instruction.md").read_text().startswith("# Rules")
    assert variant["record"]["harness_sha256"]==payload_digest(kind="agent_harness",answers={},path=subject)
    # The lease-placed proxy is configured with the candidate's sampling, not the configured one.
    class Compute:
        def put(self,lease,src,dst):pass
        def exec(self,lease,argv,timeout_s,env=None):return SimpleNamespace(exit_code=0,stdout="")
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="")
        def env_out_of_band(self):return True
    original=hw.wait_serve_healthy;hw.wait_serve_healthy=lambda *a,**k:None
    try:
        s._lease_proxy(Compute(),"lease",worker_model="/job/frozen_model",upstream="http://127.0.0.1:8000/v1",
                       public_host="10.0.0.2",
                       evidence=evidence,fixed=variant["fixed"])
    finally:
        hw.wait_serve_healthy=original
    assert json.loads((evidence/"proxy.json").read_text())["fixed"]=={**FIXED,"temperature":0.7}
    # Weights evaluations keep the configured job unchanged.
    assert hw.HarborWeightsScorer._variant(s,evidence,None)=={}
    assert s._proxy_settings()["fixed"]==FIXED


def test_the_scorer_refuses_the_live_tree_and_a_baseline_it_was_not_bound_to(tmp_path):
    s=scorer(tmp_path)
    live=harness(tmp_path/"ws")
    with pytest.raises(ValueError,match="live Agent tree"):
        s(live)
    with pytest.raises(ValueError,match="reference harness"):
        s(harness(tmp_path/"other"),baseline=True)


def test_the_harness_evaluation_registers_under_its_own_name_and_kind(tmp_path):
    registry=AdapterRegistry()
    calls=[]
    def scored(path,*,baseline=False,provenance=None,split=None):
        calls.append((path,baseline));return {"harbor_score":0.4,"n_total":120,"n_errored_trials":3}
    protocol={"dataset":{"path":"/d","sha256":"0"*64},"harness_policy":POLICY}
    fingerprint=register_harbor_evaluation(registry,scorer=scored,protocol=protocol,split="s",name="harbor_harness",
                                           candidate_kind="agent_harness",extra_sources=("harbor_harness.py",))
    assert fingerprint!=register_harbor_evaluation(AdapterRegistry(),scorer=scored,protocol=protocol,split="s")
    target={"split":"s","metrics":[{"id":"accuracy"}],"evaluator_runtime":{"fingerprint":fingerprint},
            "execution_context":{"purpose":"reference","reference_id":"generation_harness"}}
    backend=registry.create("evaluation_backend","harbor_harness",target=target)
    assert backend.capabilities().candidate_kinds==frozenset({"agent_harness"})
    receipt=registry.create("evaluation","harbor_harness",target=target).score(tmp_path/"h",target,run_dir=tmp_path/"r")
    assert receipt.adapter=="harbor_harness" and receipt.metrics["accuracy"]==0.4 and calls[0][1] is True


def options(tmp_path,**extra):
    return dict(dataset={"path":"/d","sha256":"0"*64},agent={"name":"terminus-2","model_name":"openai/candidate"},
                environment={"type":"brainbox"},proxy={"codec":"/c.py","codec_sha256":"0"*64,"fixed":dict(FIXED),
                                                       "max_context":65536},
                serve={"image":"img@sha256:"+"0"*64},harbor_python=sys.executable,**extra)


def test_the_plugin_validates_its_model_and_policy(tmp_path):
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    good=dict(model={"path":str(tmp_path),"sha256":"1"*64},harness={"sampling_bounds":{"temperature":[0.0,1.5]}},
              reference_id="generation_harness",delivery="system_prompt")
    plugin=HarborHarnessEvaluation(**options(tmp_path),**good)
    assert plugin.candidate_source=="agent" and plugin.harness_policy["sampling_bounds"]=={"temperature":[0.0,1.5]}
    for bad in ({**good,"model":{"path":"rel","sha256":"1"*64}},{**good,"reference_id":""},
                {**good,"harness":{"sampling_bounds":{"temperature":[1.2,1.5]}}},
                {**good,"harness":{"sampling_bounds":{"max_tokens":[512,65536]}}},{**good,"harness":{"other":1}}):
        with pytest.raises(ValueError):
            HarborHarnessEvaluation(**options(tmp_path),**bad)
    with pytest.raises(ValueError,match="candidate source"):
        HarborHarnessEvaluation(**options(tmp_path,candidate_source="agent"),**good)
    with pytest.raises(ValueError,match="runtime.*not applied"):
        plugin.candidate_digest(GEN0)  # screened under the configured policy, which fixes no scope
    full=HarborHarnessEvaluation(**options(tmp_path),**{**good,"harness":{"fixed":POLICY["fixed"],
                                                                        "tool_options":POLICY["tool_options"]}})
    assert full.candidate_digest(GEN0)==payload_digest(kind="agent_harness",answers={},path=GEN0)


# ---- how a candidate harness reaches the model -------------------------------
def test_the_delivery_mechanism_is_declared_and_never_defaulted(tmp_path):
    """No value is the platform's choice: a run states one, and a bad one is refused."""
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    assert hh.DELIVERIES==("instruction","system_prompt","custom_agent")
    good=dict(model={"path":str(tmp_path),"sha256":"1"*64},harness={},reference_id="generation_harness")
    with pytest.raises(TypeError):
        HarborHarnessEvaluation(**options(tmp_path),**good)
    with pytest.raises(ValueError,match="delivery"):
        HarborHarnessEvaluation(**options(tmp_path),**good,delivery="whatever")
    with pytest.raises(TypeError):
        hh.load_harness(harness(tmp_path/"d"),POLICY,base_fixed=FIXED)
    with pytest.raises(ValueError,match="delivery"):
        load(harness(tmp_path/"e"),delivery="prompt")


def test_the_delivery_is_part_of_the_evaluation_protocol(tmp_path):
    """Two arms are two protocols: one cannot adopt the other's baseline receipt."""
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    model=tmp_path/"m";model.mkdir();(model/"config.json").write_text("{}")
    good=dict(model={"path":str(model),"sha256":"1"*64},harness={},reference_id="generation_harness")
    extras={name:HarborHarnessEvaluation(**options(tmp_path),**good,delivery=name)._protocol_extra(None)
            for name in hh.DELIVERIES}
    assert {name:extra["harness_delivery"] for name,extra in extras.items()}=={n:n for n in hh.DELIVERIES}


def test_a_system_prompt_delivery_leaves_the_task_statement_untouched(tmp_path):
    """v02gpu-c2-aime26h-20261116c scored the harness inside instruction.md; this does not."""
    import multivac_rsi_evals_harbor.harbor_weights as hw
    subject=harness(tmp_path/"c")
    s=scorer(tmp_path,delivery="system_prompt")
    evidence=tmp_path/"ev";evidence.mkdir()
    variant=s._variant(evidence,subject)
    assert "dataset_path" not in variant and not (evidence/"dataset").exists()
    job=s.job_protocol(evidence/"records.jsonl",variant)
    assert job["dataset"]["path"]==s.protocol["dataset"]["path"]
    assert (Path(job["dataset"]["path"])/"t1/instruction.md").read_text()=="Problem t1."
    assert variant["system"].startswith("# Rules") and "## Skill: check" in variant["system"]
    assert variant["record"]["delivery"]=="system_prompt"
    assert (evidence/"system_prompt.md").read_text()==variant["system"]
    assert s._proxy_settings(variant["fixed"],variant["system"])["system"]==variant["system"]
    class Compute:
        def put(self,lease,src,dst):pass
        def exec(self,lease,argv,timeout_s,env=None):return SimpleNamespace(exit_code=0,stdout="")
        def connect_exec(self,lease,argv,timeout_s):return SimpleNamespace(exit_code=0,stdout="")
        def env_out_of_band(self):return True
    original=hw.wait_serve_healthy;hw.wait_serve_healthy=lambda *a,**k:None
    try:
        s._lease_proxy(Compute(),"lease",worker_model="/job/frozen_model",upstream="http://127.0.0.1:8000/v1",
                       public_host="10.0.0.2",
                       evidence=evidence,fixed=variant["fixed"],system=variant["system"])
    finally:
        hw.wait_serve_healthy=original
    assert json.loads((evidence/"proxy.json").read_text())["system"]==variant["system"]


def test_a_custom_agent_delivery_stages_skills_the_engine_discovers(tmp_path):
    subject=harness(tmp_path/"c")
    s=scorer(tmp_path,delivery="custom_agent")
    evidence=tmp_path/"ev";evidence.mkdir()
    variant=s._variant(evidence,subject)
    # The agents file is the system message; the skills are the engine's own mechanism.
    assert variant["system"].startswith("# Rules") and "## Skill: check" not in variant["system"]
    staged=[Path(p) for p in variant["agent_skills"]]
    assert [p.name for p in staged]==["check"]
    assert (staged[0]/hh.SKILL_FILE).read_text().startswith("---\nname: check\n")
    job=s.job_protocol(evidence/"records.jsonl",variant)
    assert job["agent"]["skills"]==variant["agent_skills"] and "skills" not in s.protocol["agent"]
    assert job["dataset"]["path"]==s.protocol["dataset"]["path"]
    assert variant["record"]["agent_skills"]==["check"]


def test_a_prompt_template_is_refused_where_the_instruction_is_not_written(tmp_path):
    """A field the evaluation would not apply is refused, not quietly dropped."""
    for index,delivery in enumerate(("system_prompt","custom_agent")):
        root=harness(tmp_path/str(index),prompt={"agents":"AGENTS.md","template":"t.md"})
        (root/"skills/check.md").unlink();(root/"skills").rmdir()
        (root/"t.md").write_text("Task:\n{instruction}")
        with pytest.raises(ValueError,match="template"):
            load(root,delivery=delivery)
    applied=load(harness(tmp_path/"s"),delivery="system_prompt")
    with pytest.raises(ValueError,match="instruction delivery"):
        hh.render_instruction("Find N.",applied)
    with pytest.raises(ValueError,match="custom_agent"):
        hh.stage_agent_skills(applied,tmp_path/"stage")
    with pytest.raises(ValueError,match="system message"):
        hh.system_prompt(load(harness(tmp_path/"i")))
    # prefix/suffix wrap what the harness says; with nothing to wrap they are refused
    # at submission, not dropped at score time.
    bare=empty_harness(tmp_path/"bare")
    declared=json.loads((bare/"harness.json").read_text())
    (bare/"harness.json").write_text(json.dumps({**declared,"prompt":{"prefix":"P|"}}))
    with pytest.raises(ValueError,match="says nothing"):
        load(bare,delivery="system_prompt")
    # Under instruction delivery they still wrap the instruction, as they always did.
    assert hh.render_instruction("Find N.",load(bare))=="P|Find N."


def test_the_delivery_reaches_the_receipt_a_reader_compares_scores_with(tmp_path):
    registry=AdapterRegistry()
    def scored(path,*,baseline=False,provenance=None,split=None):
        return {"harbor_score":0.4,"n_total":120,"n_errored_trials":3,"delivery":"system_prompt"}
    protocol={"dataset":{"path":"/d","sha256":"0"*64},"harness_delivery":"system_prompt"}
    fingerprint=register_harbor_evaluation(registry,scorer=scored,protocol=protocol,split="s",name="harbor_harness",
                                           candidate_kind="agent_harness",extra_sources=("harbor_harness.py",))
    target={"split":"s","metrics":[{"id":"accuracy"}],"evaluator_runtime":{"fingerprint":fingerprint},
            "execution_context":{"purpose":"candidate"}}
    receipt=registry.create("evaluation","harbor_harness",target=target).score(tmp_path/"h",target,run_dir=tmp_path/"r")
    assert receipt.metadata["delivery"]=="system_prompt"
    assert json.loads((tmp_path/"r/receipt.json").read_text())["metadata"]["delivery"]=="system_prompt"
    other=register_harbor_evaluation(AdapterRegistry(),scorer=scored,split="s",name="harbor_harness",
                                     protocol={**protocol,"harness_delivery":"instruction"},
                                     candidate_kind="agent_harness",extra_sources=("harbor_harness.py",))
    assert other!=fingerprint


# ---- the no-harness control arm ---------------------------------------------
def test_the_shipped_control_harness_applies_nothing_at_all(tmp_path):
    """The third arm: the same base model, the dataset as shipped, the configured sampling."""
    full=hh.validate_policy({"fixed":POLICY["fixed"],"sampling_bounds":POLICY["sampling_bounds"],
                             "tool_options":POLICY["tool_options"]},base_fixed=FIXED,max_context=65536)
    for delivery in hh.DELIVERIES:
        applied=load(NONE,full,delivery=delivery)
        assert applied["context"]=="" and applied["sampling"]==FIXED and applied["agent_kwargs"]=={}
        if delivery=="instruction":
            assert hh.render_instruction("Find N.",applied)=="Find N."
        else:
            assert hh.system_prompt(applied)==""
    s=scorer(tmp_path,delivery="system_prompt")
    evidence=tmp_path/"ev";evidence.mkdir()
    variant=s._variant(evidence,NONE)
    assert variant["system"]=="" and variant["fixed"]==FIXED
    # The configured agent keeps its own arguments: the arms differ only in the harness.
    assert s.job_protocol(evidence/"r.jsonl",variant)["agent"]["kwargs"]=={"parser_name":"json","max_turns":200}


def test_a_run_may_bind_a_control_reference_beside_the_compared_one(tmp_path):
    """Three-way means two Host-bound references, each measured as the reference it is."""
    s=scorer(tmp_path,delivery="system_prompt")
    reference,control=harness(tmp_path/"gen0"),empty_harness(tmp_path/"ctl")
    s.bind_reference("generation_harness",reference)
    s.bind_reference("no_harness",control)
    assert set(s.bound_references)=={"generation_harness","no_harness"}
    assert all(s._bound_reference(Path(bound).resolve()) for bound in (reference,control))
    stranger=harness(tmp_path/"other")
    assert not s._bound_reference(Path(stranger).resolve())
    with pytest.raises(ValueError,match="reference harness"):
        s(stranger,baseline=True)


def test_only_the_configured_baseline_reference_becomes_the_gain_baseline(tmp_path):
    """The control arm is measured, not compared against: it must not replace the baseline receipt."""
    registry=AdapterRegistry()
    measured={"generation_harness":0.25,"no_harness":0.40}
    def scored(path,*,baseline=False,provenance=None,split=None):
        return {"harbor_score":measured[Path(path).name],"n_total":120,"n_errored_trials":2,
                "delivery":"system_prompt"}
    receipts=tmp_path/"baseline_receipt.json"
    protocol={"dataset":{"path":"/d","sha256":"0"*64},"harness_delivery":"system_prompt"}
    fingerprint=register_harbor_evaluation(registry,scorer=scored,protocol=protocol,split="s",
                                           baseline_receipt_path=receipts,name="harbor_harness",
                                           candidate_kind="agent_harness",baseline_reference_id="generation_harness")
    def measure(reference_id):
        target={"split":"s","metrics":[{"id":"accuracy"}],"evaluator_runtime":{"fingerprint":fingerprint},
                "execution_context":{"purpose":"reference","reference_id":reference_id}}
        adapter=registry.create("evaluation","harbor_harness",target=target)
        return adapter.score(tmp_path/reference_id,target,run_dir=tmp_path/("r-"+reference_id))
    assert measure("generation_harness").metrics["accuracy"]==0.25
    assert json.loads(receipts.read_text())["metrics"]["accuracy"]==0.25
    assert measure("no_harness").metrics["accuracy"]==0.40
    assert json.loads(receipts.read_text())["metrics"]["accuracy"]==0.25
    assert json.loads(receipts.read_text())["metadata"]["reference_id"]=="generation_harness"


def test_the_harness_evaluation_binds_every_split_it_declared(tmp_path):
    """A harness run holds a split out, so ``bind`` must register all of them.

    With only the gate split accepted, a run would spend its whole session on the
    gate and be refused at the final protocol, which measures the held-out split.
    """
    from types import SimpleNamespace
    from multivac_rsi.adapters import AdapterRegistry
    from multivac_rsi_evals_harbor.harbor import tree_sha256
    from multivac_rsi_evals_harbor.harbor_evaluation import evaluator_fingerprint
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    gate, held = tmp_path / "gate", tmp_path / "held"
    for root, name in ((gate, "g1"), (held, "h1")):
        (root / name).mkdir(parents=True)
        (root / name / "task.toml").write_text("name = '%s'\n" % name, encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    declared = {"gate": {"path": str(gate), "sha256": tree_sha256(gate)},
                "held": {"path": str(held), "sha256": tree_sha256(held)}}
    plugin = HarborHarnessEvaluation(**{k: v for k, v in options(tmp_path).items() if k != "dataset"},
                                     datasets=declared, model={"path": str(model), "sha256": "1" * 64},
                                     harness={"sampling_bounds": {"temperature": [0.0, 1.5]}},
                                     reference_id="generation_harness", delivery="system_prompt")
    # What prepare reads from the package: the split its gate scores.
    plugin.split, plugin.splits = "gate", tuple(declared)
    plugin.protocol = {"dataset": declared["gate"], "datasets": declared, "harness_policy": plugin.harness_policy}
    fingerprint = evaluator_fingerprint(plugin.protocol, extra_sources=HarborHarnessEvaluation.EXTRA_SOURCES)
    host = SimpleNamespace(run_dir=tmp_path / "run",
                           artifacts=SimpleNamespace(add_path=lambda path: SimpleNamespace(sha256="1" * 64),
                                                     resolve=lambda ref: model))
    registry = AdapterRegistry()
    plugin.bind(SimpleNamespace(host=host), registry, tmp_path / "ws")

    def target(split):
        return {"split": split, "metrics": [{"id": "accuracy"}], "execution_context": {},
                "evaluator_runtime": {"fingerprint": fingerprint}}

    for split in declared:
        assert registry.create("evaluation", "harbor_harness", target=target(split)).splits == ("gate", "held")
    with pytest.raises(ValueError, match="split"):
        registry.create("evaluation", "harbor_harness", target=target("other"))
