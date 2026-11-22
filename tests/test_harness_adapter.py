from __future__ import annotations

from pathlib import Path

from multivac_rsi.runner.harness import HarnessAdapterBridge, HarnessCapabilities, HarnessMessage, HarnessTurnResult


class _Harness:
    def capabilities(self):
        return HarnessCapabilities(name="fake", open_source=True, tools=True)

    def start(self, *, workdir, config):
        self.started = (Path(workdir), dict(config))

    def stop(self):
        self.stopped = True

    def run_turn(self, prompt, *, session_id=None):
        return HarnessTurnResult(messages=(HarnessMessage(role="assistant", content=f"{session_id}:{prompt}"),))


def test_harness_bridge_exposes_session_workspace_tools_and_resume(tmp_path):
    bridge = HarnessAdapterBridge(_Harness())
    bridge.start(workdir=tmp_path, config={"x": 1})
    assert bridge.workspace == tmp_path
    assert bridge.tools() == ("tools",)
    session = bridge.session("s1")
    assert session.run_turn("hello").messages[-1].content == "s1:hello"
    assert session.resume("again").messages[-1].content == "s1:again"
    assert bridge.resume("s2", "resume").messages[-1].content == "s2:resume"
    bridge.stop()


def test_harness_bridge_rejects_missing_surface():
    try:
        HarnessAdapterBridge(object())
    except TypeError as exc:
        assert "run_turn" in str(exc)
    else:
        raise AssertionError("incomplete harness accepted")
