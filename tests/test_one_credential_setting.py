"""Every configured model call names the same credential setting.

Six names used to mean one pool.  ``RSI_ASTRA_DRIVER_KEY`` and
``RSI_CLAUDE_DRIVER_KEY`` read the *same file*; ``RSI_SOLVER_KEY`` read the
same file as ``RSI_DRIVER_KEY``.  So a run could not be told from its
configuration which balance it was spending, and four of the names reported an
identical remaining balance when probed one after another -- they were one
account wearing five labels.  A sixth, ``RSI_TENSORIS_DRIVER_KEY``, belonged to
a different endpoint, and sending it to the gateway returned *401 Invalid
token*, which reads as a bad key rather than as the wrong address.

One setting cannot misreport which account a run spends.  Which endpoint and
which file that setting resolves to stays a site-profile matter, where a
deployment's real values live and where the platform never hard-codes them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The one credential setting a configured model call may name.
ONLY = "RSI_DRIVER_KEY"

#: Any ``RSI_*KEY``-shaped credential setting, so a *new* name is caught too
#: rather than only the five that were retired.
KEY_SETTING = re.compile(r"RSI_[A-Z0-9_]*(?:DRIVER|SOLVER|LLM|API)[A-Z0-9_]*KEY")

#: ``RSI_AGENT_DRIVER_API_KEY`` is the name a *harness* reads from its own
#: environment, set by ``agent_driver.driver_env``; it is not a setting a
#: configuration chooses.  ``RSI_TEST_DRIVER_KEY`` exists only inside tests.
NOT_A_CONFIGURED_SETTING = frozenset({"RSI_AGENT_DRIVER_API_KEY", "RSI_TEST_DRIVER_KEY"})


def _config_files() -> list[Path]:
    found: list[Path] = []
    for sub in ("examples/run_configs", "examples/config_fragments"):
        found.extend(sorted((ROOT / sub).glob("*.json")))
    return found


def test_there_are_configs_to_check():
    """A pass must not come from finding nothing."""
    assert len(_config_files()) > 50


@pytest.mark.parametrize("path", _config_files(), ids=lambda p: p.name)
def test_config_names_only_the_one_credential_setting(path):
    named = {
        name
        for name in KEY_SETTING.findall(path.read_text(encoding="utf-8"))
        if name not in NOT_A_CONFIGURED_SETTING
    }
    assert named <= {ONLY}, f"{path.name} names {sorted(named - {ONLY})}"


def test_shipped_site_template_declares_one_credential_file():
    """The template is what a deployment copies, so it carries the shape."""
    doc = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))
    assert list(doc["credential_files"]) == [ONLY]


def test_api_key_env_defaults_are_the_one_setting():
    """Wherever a fragment states the setting explicitly, it states this one."""
    stated: dict[str, set[str]] = {}
    for path in _config_files():
        for match in re.finditer(r'"api_key_env"\s*:\s*"([^"]+)"', path.read_text(encoding="utf-8")):
            stated.setdefault(match.group(1), set()).add(path.name)
    assert set(stated) <= {ONLY}, {k: sorted(v) for k, v in stated.items() if k != ONLY}
