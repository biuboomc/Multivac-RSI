"""Pre-launch validation for compute.options.workspace_root against run_dir."""
from __future__ import annotations

import json
import pytest

from multivac_rsi.run_config import RunConfig


def test_check_rejects_nested_workspace_root_before_launch(tmp_path):
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    raw["compute"] = {"backend": "docker", "options": {"workspace_root": "{run_dir}/workspace"}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfg = RunConfig.load(path)
    with pytest.raises(ValueError, match="compute.options.workspace_root must resolve to run_dir"):
        cfg.check()


def test_check_accepts_run_dir_workspace_root(tmp_path):
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    raw["compute"] = {"backend": "docker", "options": {"workspace_root": "{run_dir}"}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfg = RunConfig.load(path)
    cfg.check()
