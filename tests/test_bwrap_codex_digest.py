"""Contract: vendored bwrap must match Codex-bundled digest pin.

Codex CLI embeds an expected sha256 for /opt/harness/bin/bwrap and fails
closed with BWRAP_DIGEST_MISMATCH when a system bubblewrap is substituted.
The pin lives at docker/agent-runner/bwrap.codex-digest (versioned).
vendor/bin/bwrap is gitignored — when present locally, assert it matches.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST_FILE = ROOT / "docker" / "agent-runner" / "bwrap.codex-digest"
VENDOR_BWRAP = ROOT / "docker" / "agent-runner" / "vendor" / "bin" / "bwrap"

_SHA256_LINE = re.compile(r"^sha256:([0-9a-f]{64})\s*$")


def _read_pin() -> str:
    assert DIGEST_FILE.is_file(), f"missing pin file: {DIGEST_FILE}"
    text = DIGEST_FILE.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 1, f"pin must be exactly one line, got {len(lines)}"
    m = _SHA256_LINE.match(lines[0])
    assert m, f"pin format must be sha256:<64 hex>, got {lines[0]!r}"
    return m.group(1)


def test_bwrap_codex_digest_pin_format():
    digest = _read_pin()
    assert len(digest) == 64
    # Codex 0.154.0 codex-resources/bwrap (x86_64-unknown-linux-musl)
    assert digest == "01fb705f067bd5365b63d8ad2323a61c8d007733ca5e649437e086f3fb9935d8"


def test_vendor_bwrap_matches_pin_when_present():
    expected = _read_pin()
    if not VENDOR_BWRAP.is_file():
        return  # gitignored; bake machines run scripts/sync-codex-bwrap.sh first
    data = VENDOR_BWRAP.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    assert got == expected, (
        f"vendor/bin/bwrap sha256 mismatch: got={got} expected={expected}. "
        "Replace with Codex-bundled codex-resources/bwrap "
        "(scripts/sync-codex-bwrap.sh); do NOT use system /usr/bin/bwrap."
    )
    assert len(data) > 200_000, (
        f"vendor/bin/bwrap looks like tiny system bubblewrap ({len(data)} bytes); "
        "Codex musl bwrap is ~530KB"
    )
