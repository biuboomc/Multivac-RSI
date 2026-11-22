"""Step 7: both consoles show how a run's loop and stack changed.

The web console's run panel and the live Monitor read one shape,
``run_facts.structure``: the per-layer structure version timeline with each
version's diff, the stack topology over rounds and who drove whom, the op table,
op definitions with their review and script leases, refused patches, and the
stack edits.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import urlopen

from multivac_rsi.monitoring.server import create_server
from multivac_rsi.monitoring.store import RunStore
from tests.test_run_structure import _host
from tests.test_runs_web import a_run, fetch

STATIC = Path(__file__).resolve().parents[1] / "src/multivac_rsi/monitoring/static"


def test_the_web_console_run_panel_carries_the_structure(tmp_path):
    from multivac_rsi.runs_web import PAGE, serve
    runs = tmp_path / "runs"
    run = a_run(runs, "stack-demo")
    host = _host(tmp_path / "fixture")
    for name in ("monitor_trajectory.jsonl",):
        (run / name).write_text((run / name).read_text() + (host / name).read_text())
    import shutil
    shutil.copytree(host / "loop", run / "loop")
    shutil.copytree(host / "children", run / "children")
    (tmp_path / "store").mkdir()
    running = serve(runs, tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        _status, detail = fetch(running.url + "api/run/stack-demo")
    finally:
        running.stop()
    facts = detail["structure"]
    assert [(e["round"], e["op"], e["label"]) for e in facts["stack_edits"]] == [(1, "insert", "L2"),
                                                                              (3, "remove", "L2")]
    assert facts["layers"][0]["versions"][1]["diff"]
    for needed in ("structurePanel(data.structure)", "stack edits", "version timeline",
                   "who drives whom", "op definitions", "refused patches"):
        assert needed in PAGE, needed


def test_the_monitor_serves_the_structure_of_the_stack_any_layer_belongs_to(tmp_path):
    host = _host(tmp_path / "runs")
    (host / "task_spec.json").write_text(json.dumps({"task_id": "lut"}))
    (host / "children/l001-081af6/run/task_spec.json").write_text(json.dumps({"task_id": "lut"}))
    store = RunStore([tmp_path / "runs"])
    keys = {store.name(run): key for key, run in store.runs().items()}
    child = next(key for name, key in keys.items() if name.endswith("l001-081af6/run"))
    facts = store.structure(child)
    assert facts["root"] == store.name(host)
    assert [e["op"] for e in facts["stack_edits"]] == ["insert", "remove"]
    server = create_server(store, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/runs/{child}/structure") as response:
            served = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
    assert served["stack_edits"] == facts["stack_edits"]
    assert [d["reason"] for d in served["drivers"] if d["event"] == "driver_transferred"] == [
        "handoff", "reclaimed"]


def test_the_monitor_page_has_a_structure_panel_that_reads_that_route():
    page = (STATIC / "index.html").read_text()
    script = (STATIC / "app.js").read_text()
    assert 'id="structure-panel"' in page
    assert "/structure" in script and "renderStructure" in script
    for label in ("栈编辑", "版本时间线", "谁驱动谁", "操作定义", "被拒绝的补丁"):
        assert label in script, label
