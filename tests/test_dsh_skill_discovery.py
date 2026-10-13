"""DSH resolves the startup skill the first-turn prompt names."""
from rsiplat.runner.engines import DshHarness
from rsiplat.runner.skills import load_platform_skill, seed_discoverable_skills


def test_only_frontmatter_skills_are_seeded_flat(tmp_path):
    written = seed_discoverable_skills(tmp_path / "skills")
    assert [path.name for path in written] == ["rsiplat-startup.md"]
    assert written[0].read_text() == load_platform_skill("rsiplat-startup.md")


def test_seeding_keeps_existing_agent_edits_unless_forced(tmp_path):
    root = tmp_path / "skills"
    seed_discoverable_skills(root)
    (root / "rsiplat-startup.md").write_text("---\nname: rsiplat-startup\ndescription: edited\n---\n")
    seed_discoverable_skills(root)
    assert "edited" in (root / "rsiplat-startup.md").read_text()
    seed_discoverable_skills(root, force=True)
    assert "edited" not in (root / "rsiplat-startup.md").read_text()


def test_dsh_start_seeds_its_user_skill_root(tmp_path):
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        assert (harness._surface.paths.profile / "skills" / "rsiplat-startup.md").is_file()
    finally:
        harness.stop()
