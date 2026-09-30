import json
from pathlib import Path
import tarfile

from rsiplat.runner.session_evidence import capture, env_secrets


def test_secret_discovery_covers_other_providers_without_redacting_token_limits():
    assert set(env_secrets({"CLOUD_ACCESS_KEY": "private-access", "SERVICE_TOKEN": "private-token",
                            "RSI_MAX_TOKENS": "65536", "TOKENIZERS_PARALLELISM": "false"})) == {
        "private-access", "private-token"
    }


def test_session_evidence_redacts_keys_and_gate_token_and_excludes_snapshots(tmp_path: Path):
    sessions = tmp_path / ".codex/sessions"
    sessions.mkdir(parents=True)
    (sessions / "run.jsonl").write_text(json.dumps({"api": "sk-test-123", "gate": "gate-private-456", "method": "change source"}) + "\n")
    snapshot = tmp_path / ".codex/shell_snapshots"
    snapshot.mkdir()
    (snapshot / "env.sh").write_text("do not collect this secret")
    output = tmp_path / "evidence.tar.gz"
    result = capture(tmp_path, output, ["gate-private-456"])
    assert result["session_files"] == 1
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {".codex/sessions/run.jsonl", "manifest.json"}
        body = archive.extractfile(".codex/sessions/run.jsonl").read().decode()
        assert "sk-test-123" not in body and "gate-private-456" not in body
        assert json.loads(body)["method"] == "change source"
        assert json.loads(archive.extractfile("manifest.json").read())["sanitized"] is True
