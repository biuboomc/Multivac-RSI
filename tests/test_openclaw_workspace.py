from __future__ import annotations

import pytest

import importlib
from pathlib import Path

from multivac_rsi.plugin_reference import resolve

# The OpenClaw harness layout is WildClawBench package code, not a platform module.
_entry, = resolve("multivac_rsi.task_evaluations", ("wild=package:adapters:WildClawBenchEvaluation",),
                  package_root=Path(__file__).resolve().parents[1] / "examples/task_packages/wildclawbench_openclaw")
_harness = importlib.import_module(_entry.load().__module__.rpartition(".")[0] + ".openclaw_harness")
openclaw_harness_manifest, validate_openclaw_harness = (_harness.openclaw_harness_manifest,
                                                        _harness.validate_openclaw_harness)


def _workspace(root):
    root.mkdir()
    (root / "AGENTS.md").write_text("# Agent\n", encoding="utf-8")
    (root / "SOUL.md").write_text("Be careful.\n", encoding="utf-8")
    (root / "memory").mkdir()
    (root / "memory/2026-11-01.md").write_text("A durable note.\n", encoding="utf-8")
    (root / "skills/research/references").mkdir(parents=True)
    (root / "skills/research/SKILL.md").write_text("---\nname: research\n---\n", encoding="utf-8")
    (root / "skills/research/references/tips.md").write_text("Verify sources.\n", encoding="utf-8")
    (root / "hooks/audit").mkdir(parents=True)
    (root / "hooks/audit/HOOK.md").write_text("---\nname: audit\n---\n", encoding="utf-8")
    (root / "hooks/audit/handler.js").write_text("export default {};\n", encoding="utf-8")
    return root


def test_portable_openclaw_harness_has_a_small_deterministic_surface(tmp_path):
    root = _workspace(tmp_path / "workspace")
    expected = [
        "AGENTS.md", "SOUL.md", "hooks/audit/HOOK.md", "hooks/audit/handler.js",
        "memory/2026-11-01.md", "skills/research/SKILL.md", "skills/research/references/tips.md",
    ]
    assert validate_openclaw_harness(root) == expected
    manifest = openclaw_harness_manifest(root)
    assert manifest["files"] == expected and manifest["size_bytes"] > 0


@pytest.mark.parametrize("change, message", [
    (lambda root: (root / "openclaw.json").write_text("{}"), "documented root files"),
    (lambda root: (root / "secrets").mkdir(), "workspace documents"),
    (lambda root: (root / "skills/research/SKILL.md").unlink(), "requires SKILL.md"),
    (lambda root: (root / "hooks/audit/HOOK.md").unlink(), "requires HOOK.md"),
    (lambda root: (root / "memory/blob.bin").write_bytes(b"x"), "memory files"),
    (lambda root: (root / "skills/research/blob.bin").write_bytes(b"x"), "recognized text"),
    (lambda root: (root / "AGENTS.md").unlink(), "requires AGENTS.md"),
])
def test_workspace_rejects_unreviewed_or_ambiguous_surfaces(tmp_path, change, message):
    root = _workspace(tmp_path / "workspace")
    change(root)
    with pytest.raises(ValueError, match=message):
        validate_openclaw_harness(root)


def test_workspace_rejects_links_and_non_text_payloads(tmp_path):
    root = _workspace(tmp_path / "workspace")
    (root / "skills/research/link.md").symlink_to(root / "AGENTS.md")
    with pytest.raises(ValueError, match="links"):
        validate_openclaw_harness(root)
    (root / "skills/research/link.md").unlink()
    (root / "skills/research/opaque.md").write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        validate_openclaw_harness(root)
