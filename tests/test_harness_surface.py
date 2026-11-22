from pathlib import Path

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.runner import (
    ensure_all_surfaces,
    list_harnesses,
    load_harness,
    restore_surface,
    snapshot_surface,
)
from multivac_rsi.runner.engines import KNOWN_ENGINES
from multivac_rsi.runner.main import main
from multivac_rsi.runner.workspace import HarnessSurface


def test_known_engines_include_opencode_pi():
    names = set(list_harnesses())
    assert {"dsh", "codex", "opencode", "pi"} <= names


def test_surface_layout_and_snapshot_restore(tmp_path: Path):
    surf = HarnessSurface(tmp_path, "opencode")
    surf.ensure()
    (surf.paths.skills / "demo.md").write_text("# demo\n", encoding="utf-8")
    store = ArtifactStore(tmp_path / "arts")
    ref = snapshot_surface(store, tmp_path, "opencode")
    # mutate then restore
    (surf.paths.skills / "demo.md").write_text("# changed\n", encoding="utf-8")
    restore_surface(store, ref, tmp_path, "opencode")
    assert (tmp_path / "harness/opencode/skills/demo.md").read_text(encoding="utf-8") == "# demo\n"


def test_ensure_all_surfaces(tmp_path: Path):
    surfaces = ensure_all_surfaces(tmp_path, KNOWN_ENGINES)
    assert set(surfaces) == set(KNOWN_ENGINES)
    for eng, s in surfaces.items():
        assert (tmp_path / "harness" / eng / "profile").is_dir()
        assert (tmp_path / "harness" / eng / "plugins").is_dir()
        assert (tmp_path / "harness" / eng / "skills").is_dir()


def test_main_list_and_init(tmp_path: Path, capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "opencode" in out and "pi" in out
    assert main(["--init-surfaces", "--workdir", str(tmp_path)]) == 0
    assert (tmp_path / "harness" / "pi" / "skills").is_dir()
