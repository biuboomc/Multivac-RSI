"""Agent workspace copies must not contain eval items. GPU=0."""

from __future__ import annotations

from pathlib import Path

from multivac_rsi.agent_stage import stage_multivac_rsi_for_agent


def test_staged_package_omits_eval_profiles(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "src" / "multivac_rsi"
    dest = tmp_path / "multivac_rsi"
    stage_multivac_rsi_for_agent(src, dest)
    assert (dest / "agent_cli.py").is_file()
    assert not (dest / "eval_profiles").exists()
    blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in dest.rglob("*") if p.is_file())
    assert "Keanu Reeves" not in blob
    assert "The Peter Principle" not in blob
