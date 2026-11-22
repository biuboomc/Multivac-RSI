"""The second UI batch (notes/ui-live-in-turn-plan, part two): what each console says about a live run.

A run waiting for a machine, a live run's window, a line cut at the edge, the engines a summary lists, a
step chart whose only point is its reference, NO_COLOR, the recent pane's model requests, a read that never
answers, and a live view that stopped. Each against the run it was seen on where there is one: the 0530
lease that waited 25 minutes, 0610's ledger and chart.
"""
from __future__ import annotations

import json
import os
import pty
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from multivac_rsi import runs
from multivac_rsi.activity import inferred, live_stopped_text
from multivac_rsi.run_chart import axis
from multivac_rsi.run_facts import fold_requests, placement, placement_text, read_facts, window
from multivac_rsi.runs import Console, Glyphs, Region, put
from tests.test_runs_console import Screen, _consoles_closed, plain_run  # noqa: F401 - autouse
from tests.test_runs_terminal import OverlayScreen, SaidTwelve

FIXTURES = Path(__file__).parent / "fixtures" / "run_facts"
DEVICE_0530 = FIXTURES / "compute_device_iea37_0530.jsonl"
LEDGER_0610 = FIXTURES / "ledger_llm_0610.jsonl"
#: When 0530's lease was asked for (its created_at), and 25 minutes after.
ASKED = 1795325488.948
LATER = ASKED + 25 * 60


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    yield
    Glyphs.ascii = False


def device_lines(count: int | None = None) -> list[str]:
    lines = DEVICE_0530.read_text(encoding="utf-8").splitlines()
    return lines if count is None else lines[:count]


def a_run_with_device(tmp_path: Path, lines: list[str]) -> Path:
    run = plain_run(tmp_path / "runs")
    (run / "compute_device.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return run


# ------------------------------------------------------------ ① placement
def test_the_0530_lease_while_it_waited_reads_as_waiting_for_compute(tmp_path):
    run = a_run_with_device(tmp_path, device_lines(5))
    waiting = placement(run, now=LATER)
    assert waiting["state"] == "starting" and waiting["role"] == "agent"
    assert waiting["lease_id"] == "lease-8fd300fda425"
    assert abs(waiting["waiting_s"] - 25 * 60) < 1
    assert placement_text(waiting) == "waiting for compute: lease starting for 25m"


def test_the_0530_lease_once_released_and_a_running_one_are_not_waiting(tmp_path):
    assert placement(a_run_with_device(tmp_path / "a", device_lines()), now=LATER) is None
    running = [json.loads(line) for line in device_lines(5)]
    for row in running:
        if row.get("type") == "resource":
            row["data"]["state"] = "running"
    lines = [json.dumps(row) for row in running]
    assert placement(a_run_with_device(tmp_path / "b", lines), now=LATER) is None
    assert placement_text(None) is None


def test_both_consoles_say_it_for_a_live_run_and_neither_for_an_ended_one(tmp_path, monkeypatch):
    from multivac_rsi import runs_web
    run = a_run_with_device(tmp_path, device_lines(5))
    facts = read_facts(run)
    live = {run.resolve()}
    assert runs_web.describe(facts, live)["placement"].startswith("waiting for compute: lease starting for ")
    assert runs_web.describe(facts, set())["placement"] is None
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=True)
    state = next(line for line in lines if line.lstrip().startswith("state"))
    assert "waiting for compute: lease starting for " in state
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=False)
    assert not any("waiting for compute" in line for line in lines)


def test_the_page_draws_the_sentence_on_the_card_the_run_panel_and_the_conversation():
    from multivac_rsi.runs_web import PAGE
    assert PAGE.count("esc(card.placement)") == 1
    assert PAGE.count("esc(f.placement)") == 2


# ------------------------------------------------------------ ② window
def test_a_live_run_idle_for_half_an_hour_has_been_running_for_that_half_hour(tmp_path):
    run = plain_run(tmp_path / "runs")
    (run / "ledger.jsonl").write_text(json.dumps({"ts": 1000.0, "kind": "note"}) + "\n"
                                      + json.dumps({"ts": 1000.0 + 3600, "kind": "note"}) + "\n")
    facts = read_facts(run)
    now = 1000.0 + 3600 + 30 * 60
    live = window(facts, True, now=now)
    assert live == {"end": now, "hours": 1.5, "so_far": True}
    ended = window(facts, False, now=now)
    assert ended == {"end": 1000.0 + 3600, "hours": 1.0, "so_far": False}


def test_a_run_with_no_ledger_row_has_no_window_live_or_not(tmp_path):
    run = plain_run(tmp_path / "runs")
    (run / "ledger.jsonl").write_text("")
    facts = read_facts(run)
    assert window(facts, True)["hours"] is None and window(facts, False)["hours"] is None


def test_the_terminal_window_row_ends_now_and_says_so_far(tmp_path, monkeypatch):
    run = plain_run(tmp_path / "runs")
    (run / "ledger.jsonl").write_text(json.dumps({"ts": time.time() - 7200, "kind": "note"}) + "\n")
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=True)
    row = next(line for line in lines if line.lstrip().startswith("window"))
    assert "(now)" in row and re.search(r"\b2\.0h so far\b", row), row


# ------------------------------------------------------------ ③ a cut line
@pytest.mark.parametrize("ascii_mode, mark", [(False, "…"), (True, "~")])
def test_a_line_cut_at_the_edge_ends_in_a_mark(ascii_mode, mark):
    Glyphs.ascii = ascii_mode
    screen = Screen(height=3, width=20)
    put(screen, 0, 2, "x" * 40)
    assert screen.lines[0] == "x" * 16 + mark and len(screen.lines[0]) == 17
    put(screen, 1, 0, "short".ljust(60))
    assert mark not in screen.lines[1], "padding cut off is not a cut line"
    put(screen, 2, 0, "y" * 19)
    assert screen.lines[2] == "y" * 19, "a line that fits is drawn whole"


@pytest.mark.parametrize("ascii_mode, mark", [(False, "\u2026"), (True, "~")])
def test_at_80_columns_every_cut_row_of_the_run_screen_ends_in_the_mark(tmp_path, monkeypatch, ascii_mode, mark):
    """The rows were sliced before put saw them, so they fitted exactly and were cut with no mark."""
    Glyphs.ascii = ascii_mode
    run = plain_run(tmp_path / "runs")
    (run / "ledger.jsonl").write_text("".join(
        json.dumps({"ts": 1000.0 + n, "kind": "note", "note": f"note {n} " + "w" * 120}) + "\n" for n in range(8)))
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=80, live=False)
    did = [line for line in lines if "bash step" in line]
    noted = [line for line in lines if re.search(r"note \d+ w", line)]
    assert did and noted
    for line in did + noted:
        assert line.rstrip().endswith(mark) and len(line.rstrip()) == 79, line


def test_in_a_split_column_the_mark_stays_in_the_column():
    screen = OverlayScreen(height=2, width=100)
    left = Region(screen, 0, 50)
    put(left, 0, 2, "z" * 200)
    assert screen.lines[0].rstrip().endswith("…") and len(screen.lines[0].rstrip()) <= 49


# ------------------------------------------------------------ ④ engines
def test_a_summary_lists_only_the_engines_that_made_a_call():
    section = {"engines": {name: {"on": True} for name in ("claude-code", "codex", "dsh", "opencode", "pi")},
               "calls": [], "labels": {}}
    rows = [{"kind": "tool", "engine": "dsh", "seq": 1}, {"kind": "agent_text", "engine": "codex", "seq": 2}]
    shown = inferred.shown(section, rows)
    assert list(shown["engines"]) == ["dsh"]
    assert len(section["engines"]) == 5, "the section itself keeps the whole table"


def test_the_activity_command_s_summary_draws_only_dsh(tmp_path, monkeypatch, capsys):
    from multivac_rsi.activity import __main__ as cli
    section = {"schema": "s", "engines": {name: {"on": True} for name in ("claude-code", "dsh", "pi")},
               "labels": {}, "calls": [{"seq": 1, "block": "observe"}]}
    answer = {"schema": "a", "run": "r", "rows": [{"kind": "tool", "engine": "dsh", "seq": 1}],
              "summary": {"rows": 1, "inferred": {"calls": 1, "unknown": 0, "engines_off": []}},
              "inferred": section}
    monkeypatch.setattr(cli, "read_run", lambda *a, **k: answer)
    assert cli.main([str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert list(printed["inferred"]["engines"]) == ["dsh"]


# ------------------------------------------------------------ 4. the chart
REFERENCE_ONLY = {"metric": "gap", "direction": "minimize", "total_tokens": 8836,
                  "points": [{"kind": "reference", "stack_tokens": 8836, "score": 0.0, "best": 0.0}]}


@pytest.mark.parametrize("width", [140, 80])
def test_a_chart_of_only_its_reference_names_no_best(tmp_path, monkeypatch, width):
    run = plain_run(tmp_path / "runs")
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=width, live=True, chart=REFERENCE_ONLY)
    screen = "\n".join(lines)
    assert "best 0" not in screen
    title = next(line for line in lines if line.startswith("── gap"))
    assert "best —" in title
    if width >= runs.SIDE_BY_SIDE:
        # The title's column ends before the right column starts: the two cells between them are blank.
        assert title[width // 2 - 1:width // 2 + 1].strip() == "", title
    assert screen.count("reference 0") == 1
    assert screen.count("M tok") == 1


CURVE_PROBE = r"""
const out = [curve(JSON.parse(process.argv[2])), curve(JSON.parse(process.argv[3]))];
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_the_page_says_a_reference_alone_and_draws_no_curve_of_it(tmp_path):
    from multivac_rsi.runs_web import PAGE
    from tests.test_console_page_script import _function
    with_one = {**REFERENCE_ONLY, "status": "ok", "points": REFERENCE_ONLY["points"] + [
        {"kind": "candidate", "stack_tokens": 20000, "score": 0.5, "best": 0.5}]}
    script = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[0]
    helpers = script[script.index("const esc = "):script.index("\nfunction bytes(")]
    # plot's parameters destructure an object, so its body is taken up to the next function, not by braces.
    drawing = script[script.index("function plot("):script.index("\nfunction curve(")]
    from multivac_rsi.runs_web import RING_COMPONENTS
    from tests.test_runs_web_ring import DOM_SHIM
    code = DOM_SHIM + RING_COMPONENTS + "\n" + helpers + "\n" + drawing + "\n" + _function("curve") + "\n"
    probe = tmp_path / "curve.js"
    probe.write_text(code + CURVE_PROBE, encoding="utf-8")
    done = subprocess.run(["node", str(probe), json.dumps({**REFERENCE_ONLY, "status": "ok"}), json.dumps(with_one)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    alone, measured = json.loads(done.stdout)
    assert "reference 0" in alone and "no best" in alone and "<svg" not in alone
    assert "<svg" in measured and "reference-only" not in measured


def test_with_attempts_the_reference_is_a_baseline_and_not_the_best(tmp_path):
    curve = {"metric": "gap", "direction": "minimize", "points": [
        {"kind": "reference", "stack_tokens": 0, "score": 0.0, "best": 0.0},
        {"kind": "candidate", "stack_tokens": 1_000_000, "score": 0.4, "best": 0.4},
        {"kind": "candidate", "stack_tokens": 2_000_000, "score": 0.3, "best": 0.3}]}
    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    screen = Screen(height=20, width=100)
    console.draw_curve(screen, 0, curve, 100, 4)
    text = [screen.lines.get(y, "") for y in range(20)]
    assert "best 0.3 " in text[0] and "2 attempts" in text[0]
    assert any("reference 0 (baseline" in line for line in text)


def test_one_x_value_is_labelled_once():
    drawn = axis(8836, 8836, 40, unit=lambda value: f"{value / 1e6:.3g}M tok")
    assert drawn.count("M tok") == 1 and len(drawn) == 40
    assert axis(0, 2e6, 40, unit=lambda value: f"{value / 1e6:.3g}M tok").count("M tok") == 2


def test_a_long_pane_title_is_cut_before_its_note_not_written_under_it(tmp_path):
    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    screen = OverlayScreen(height=2, width=100)
    left = Region(screen, 0, 50)
    console.pane(left, 0, "a_metric_with_a_long_name · best 0.123456 · against the stack's tokens",
                 "12 attempts · minimize")
    line = screen.lines[0]
    assert "12 attempts · minimize" in line and "…" in line
    assert line.index("…") < line.index("12 attempts")


# ------------------------------------------------------------ 5. NO_COLOR
PROBE = r"""
import curses, os
from multivac_rsi.runs import Palette, put
def main(screen):
    ink = Palette(os.environ)
    put(screen, 0, 0, "plain", ink("muted"))
    put(screen, 1, 0, "failed", ink("bad"))
    screen.refresh()
curses.wrapper(main)
"""


def raw_output(environ: dict) -> bytes:
    """What a curses program writes to its terminal, read from the pty itself (tmux would redraw it)."""
    master, slave = pty.openpty()
    env = {key: value for key, value in os.environ.items() if key != "NO_COLOR"}
    env.update(environ)
    # The probe imports this checkout's package, however this pytest found it.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(runs.__file__).resolve().parents[1]),
                                                      env.get("PYTHONPATH"))))
    child = subprocess.Popen([sys.executable, "-c", PROBE], stdin=slave, stdout=slave, stderr=slave, env=env,
                             close_fds=True)
    os.close(slave)
    out = b""
    deadline = time.time() + 30
    while time.time() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        elif child.poll() is not None:
            break
    child.wait(timeout=10)
    os.close(master)
    assert child.returncode == 0, out[-500:]
    return out


def colours_set(out: bytes) -> set:
    """Every SGR parameter that sets a foreground or background colour, other than the terminal's own."""
    found = set()
    for params in re.findall(rb"\x1b\[([0-9;]*)m", out):
        for part in params.split(b";"):
            if part and (30 <= int(part) <= 37 or 40 <= int(part) <= 47 or part in (b"38", b"48")):
                found.add(int(part))
    return found


@pytest.mark.skipif(shutil.which("infocmp") is None, reason="no terminfo tools to tell xterm-256color exists")
def test_no_color_draws_in_the_terminal_s_own_colours():
    if subprocess.run(["infocmp", "xterm-256color"], capture_output=True).returncode:
        pytest.skip("no xterm-256color entry here")
    plain = raw_output({"TERM": "xterm-256color", "NO_COLOR": "1"})
    assert colours_set(plain) == set(), "NO_COLOR set a colour (ESC[37m/ESC[40m was the bug)"
    assert b"\x1b[39;49m" in plain
    coloured = raw_output({"TERM": "xterm-256color"})
    assert 38 in colours_set(coloured), "the coloured screen is the contrast: it does set colours"


# ------------------------------------------------------------ 6. recent
def ledger_0610() -> list[dict]:
    return [json.loads(line) for line in LEDGER_0610.read_text(encoding="utf-8").splitlines()]


def test_0610_s_requests_fold_to_a_third_and_keep_every_token():
    rows = ledger_0610()
    folded = fold_requests(rows)
    assert len(rows) == 90 and len(folded) == 30
    by_request: dict = {}
    for row in rows:
        key = row["data"]["request_id"]
        by_request[key] = by_request.get(key, 0) + row["tokens"]
    assert {row["data"]["request_id"]: row["tokens"] for row in folded} == by_request
    assert sum(row["tokens"] for row in folded) == sum(row["tokens"] for row in rows)
    first = folded[0]
    assert first["ts"] == rows[0]["ts"] and first["data"]["rows"] == 3
    assert re.fullmatch(r"llm call · \d+\.\ds · 8,836 tokens", first["note"]), first["note"]


def test_a_request_not_yet_settled_is_in_progress_and_other_rows_pass_through():
    rows = ledger_0610()[:2] + [{"ts": 5.0, "kind": "lease", "note": "granted"}]
    folded = fold_requests(rows, now=rows[0]["ts"] + 30)
    assert [row["note"] for row in folded] == ["llm call in progress · 30s", "granted"]


def test_the_recent_pane_draws_one_line_a_request(tmp_path, monkeypatch):
    run = plain_run(tmp_path / "runs")
    (run / "ledger.jsonl").write_text(LEDGER_0610.read_text(encoding="utf-8"))
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=False)
    recent = lines[next(y for y, line in enumerate(lines) if "── recent" in line) + 1:]
    drawn = [line for line in recent if "llm" in line]
    assert drawn and all("llm call ·" in line for line in drawn)
    assert not any("reserved" in line or "dispatched" in line for line in recent)


# ------------------------------------------------------------ the stale card
API_PROBE = r"""
const BASE = "";
let fetched = 0;
globalThis.fetch = (url, options) => new Promise((resolve, reject) => {
  fetched += 1;
  if (options && options.body) {
    setTimeout(() => resolve({ ok: true, json: async () => ({ wrote: true }) }), 150);
    return;
  }
  if (options && options.signal) options.signal.addEventListener("abort", () => {
    const error = new Error("aborted"); error.name = "AbortError"; reject(error); });
});
(async () => {
  const out = {};
  try { await api("api/runs"); out.read = "answered"; } catch (error) { out.read = error.message; }
  out.write = await api("api/launch", { x: 1 });
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_a_read_that_never_answers_is_given_up_and_a_write_is_not(tmp_path):
    from multivac_rsi.runs_web import PAGE
    script = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[0]
    start = script.index("const READ_TIMEOUT_MS")
    end = script.index("\nfunction groupOf")
    code = script[start:end].replace("const READ_TIMEOUT_MS = 30000;", "const READ_TIMEOUT_MS = 100;")
    probe = tmp_path / "api.js"
    probe.write_text(code + API_PROBE, encoding="utf-8")
    done = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout)
    assert out["read"] == "no answer in 0.1s: api/runs"
    assert out["write"] == {"wrote": True}


def test_coming_back_to_the_tab_refreshes_it():
    from multivac_rsi.runs_web import PAGE
    script = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[0]
    tick = script[script.index('addEventListener("visibilitychange"'):][:200]
    assert "document.hidden" in tick and "holding()" in tick and "load();" in tick


# ------------------------------------------------------------ a stopped live view
def test_a_stopped_live_view_is_said_and_a_running_one_is_not():
    assert live_stopped_text({"traces": [{"live_stopped": None}, {"live": True}]}) is None
    assert live_stopped_text({"traces": [{"live_stopped": "limit"}, {"live_stopped": "behind"},
                                         {"live_stopped": "limit"}]}) == "live stream stopped (behind, limit)"
    assert live_stopped_text(None) is None


class SaidAndStopped(SaidTwelve):
    def live_stopped(self):
        return "live stream stopped (verification)"


def test_the_terminal_says_the_live_view_stopped_under_what_it_did(tmp_path, monkeypatch):
    run = plain_run(tmp_path / "runs")
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=True, activity=SaidAndStopped)
    did = next(y for y, line in enumerate(lines) if "── what it did" in line)
    assert "live stream stopped (verification)" in lines[did + 1]


# ------------------------------------------------------------ helpers
def terminal_run_screen(tmp_path, monkeypatch, run: Path, *, width: int, live: bool, chart=None,
                        activity=SaidTwelve) -> list[str]:
    if chart is not None:
        from multivac_rsi import run_facts
        monkeypatch.setattr(runs, "chart", lambda _path: chart)
        # The heading's best comes from the list's own summary; let it read this chart too.
        monkeypatch.setattr(run_facts, "chart", lambda _path: chart)
    console = Console(run.parent, tmp_path, quiet_s=0.0)
    console.message, console.live = "", ({run.resolve()} if live else set())
    monkeypatch.setattr(console, "activity", activity)
    if live:
        monkeypatch.setattr(console, "where_line", lambda _facts: None)
    screen = OverlayScreen(height=48, width=width)
    console.draw_run(screen, read_facts(run))
    return [screen.lines.get(y, "") for y in range(48)]
