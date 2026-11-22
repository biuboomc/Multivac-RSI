"""The page nobody loads: its script must at least parse, and its calls land.

The web console's page is 57 KB of JavaScript inside a Python string, and for
most of this platform's life nothing has opened it -- the console was reached
through an SSH forward that was rarely set up, and the one address the operator
has in their launcher serves a *different checkout*. So a typo in this script
is invisible to every other test in this suite: the service answers, the page
is served, and the browser is where it breaks.

These two tests are the cheapest thing that would have caught it. One parses
the script with node. The other checks that every endpoint the page calls is an
endpoint the service routes, which is the failure mode a page edited beside its
service actually has.
"""
import re
import shutil
import subprocess

import pytest

from multivac_rsi import runs_web

PAGE = next(getattr(runs_web, name) for name in dir(runs_web)
            if isinstance(getattr(runs_web, name), str)
            and "<script>" in getattr(runs_web, name))

node = pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")


def _script() -> str:
    blocks = re.findall(r"<script>(.*?)</script>", PAGE, re.S)
    assert len(blocks) == 1, "the page is expected to carry exactly one script block"
    return blocks[0]


def test_the_page_carries_one_script_and_it_is_not_empty():
    assert len(_script()) > 10000


@node
def test_the_page_script_parses(tmp_path):
    path = tmp_path / "page.js"
    path.write_text(_script(), encoding="utf-8")
    done = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, (done.stderr or done.stdout)[-2000:]


def _routed() -> tuple:
    """``(exact, prefixes)``: every ``/api/...`` route the handler compares against.

    Three forms are in use and all three count: ``route == "..."``,
    ``route in ("...", "...")`` -- which is how stop, launch and clone share a
    permission check -- and ``route.startswith("...")`` for the two routes that
    carry a run name.
    """
    source = (runs_web.__file__ or "").replace(".pyc", ".py")
    text = open(source, encoding="utf-8").read()
    exact = set(re.findall(r'route == "(/api/[A-Za-z0-9_/-]*)"', text))
    for group in re.findall(r'route in \(([^)]*)\)', text):
        exact |= set(re.findall(r'"(/api/[A-Za-z0-9_/-]*)"', group))
    prefixes = set(re.findall(r'route\.startswith\("(/api/[A-Za-z0-9_/-]*)"\)', text))
    return exact, prefixes


def test_every_endpoint_the_page_calls_is_one_the_service_routes():
    calls = set(re.findall(r'api\("(api/[^"`$]*)"', _script()))
    calls |= {m for m in re.findall(r'api\(`(api/[^`$]*)', _script())}
    assert calls, "no api() calls found; this test has lost its subject"
    exact, prefixes = _routed()
    missing = []
    for call in sorted(calls):
        path = "/" + call.split("?")[0]
        if path.rstrip("/") in exact or path in exact:
            continue
        if any(path.startswith(prefix) or prefix.startswith(path) for prefix in prefixes):
            continue
        missing.append(path)
    assert not missing, "the page calls endpoints the service does not route: " + ", ".join(missing)


def test_the_desk_is_on_the_page_and_not_only_in_the_api():
    """It was in the API alone, which is how it was missed.

    The parity table counted answering an outside step as done in both
    consoles; the terminal console had a key for it and the web console had an
    endpoint, so from the page a person could watch a run waiting for an answer
    and had no way to give one."""
    for marker in ('id="desk"', "drawDesk", "answerDesk", "loadDesk",
                   "waiting on an answer"):
        assert marker in PAGE, marker


def test_the_page_says_so_when_it_may_not_answer():
    """A read-only console shows the request and says where to answer it."""
    assert "without" in PAGE and "human_step report" in PAGE


def _function(name: str) -> str:
    """One top-level function of the page script, by its name."""
    script = _script()
    start = script.find(f"function {name}(")
    assert start >= 0, f"the page has no {name}()"
    depth, at = 0, script.index("{", start)
    for at in range(at, len(script)):
        depth += {"{": 1, "}": -1}.get(script[at], 0)
        if depth == 0:
            break
    return script[start:at + 1]


@node
def test_the_refresh_leaves_an_open_confirmation_or_a_typed_field_alone(tmp_path):
    """The stop confirmation was redrawn away about 3.6 s after it opened: the
    four-second refresh redrew the run panel the input was in. The refresh now
    holds while a confirmation is open, a field has focus, or a field has text."""
    script = _script()
    tick = script[script.index("setInterval(() => {"):]
    assert "holding()" in tick[:200], "the periodic refresh does not ask whether to hold"
    harness = _function("holding") + r"""
function field(value, inside, focused) {
  return { value, matches: () => true, closest: () => inside ? {} : null, focused };
}
function page({ plan = [], active = null, fields = [] }) {
  globalThis.document = {
    activeElement: active,
    querySelector: sel => (sel.includes("#plan") && plan.length ? plan[0] : null),
    querySelectorAll: () => fields,
  };
}
globalThis.state = { acting: 1 };
page({});
if (holding() !== true) { console.error("an action in flight"); process.exit(1); }
globalThis.state = { acting: 0 };
const cases = [
  [{}, false],
  [{ plan: [field("", true)] }, true],
  [{ active: field("", true) }, true],
  [{ active: field("", false) }, false],
  [{ fields: [field("half a run na", true)] }, true],
  [{ fields: [field("", true)] }, false],
];
for (const [setup, expected] of cases) {
  page(setup);
  if (holding() !== expected) { console.error(JSON.stringify(setup), expected); process.exit(1); }
}
"""
    act = _function("act")
    assert "state.acting += 1" in act and "state.acting -= 1" in act
    # And a finished launch lets go of it, or the new run would never be listed.
    launched = _function("doLaunch")
    assert 'typed.value = ""' in launched and "typed.blur()" in launched
    path = tmp_path / "hold.js"
    path.write_text(harness, encoding="utf-8")
    done = subprocess.run(["node", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, (done.stderr or done.stdout)[-2000:]
