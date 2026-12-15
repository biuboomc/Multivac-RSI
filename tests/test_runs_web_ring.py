"""The run console's pictures: the README's eight colours and no others, its own logo, nothing fetched, and
nothing an Agent wrote reaching the page unredacted.

The components (``monitoring/static/ring_components.js``) are one file both the console and any other page
load; the console writes it into its page, so every check on the served page covers them too.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from multivac_rsi import runs_web
from multivac_rsi.runs_web import PAGE, RING_COMPONENTS, serve, shown_chart
from tests.test_runs_web import a_run, fetch

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/multivac_rsi/monitoring/static"
# Multivac-RSI white-paper editorial palette (aligned with the project homepage).
EIGHT = {
    "#FFFFFF", "#F8FAFC", "#F1F5F9", "#E2E8F0", "#CBD5E1",
    "#0F172A", "#334155", "#475569", "#64748B",
    "#B45309", "#D97706", "#FEF3C7", "#92400E",
    "#0F766E", "#F0FDFA",
    "#1D4ED8", "#EFF6FF",
    "#6D28D9", "#F5F3FF",
    "#15803D", "#F0FDF4",
    "#DC2626", "#FEF2F2",
}
SECRET = "s3cr3t-value-of-the-chart-route"

# Every way CSS or SVG can name a colour by value: hex, the functional forms, and the named colours of CSS
# Color Module 4 wherever a property or an attribute takes a colour.
HEX = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
FUNCTIONAL = re.compile(r"\b(rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)\(\s*([^)]*)\)")
CSS_NAMES = set("""
aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown burlywood
cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray
darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen
darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue
firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray green greenyellow grey honeydew
hotpink indianred indigo ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue lightslategray
lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon mediumaquamarine mediumblue
mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise mediumvioletred
midnightblue mintcream mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid
palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum powderblue purple
rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue
slateblue slategray slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white
whitesmoke yellow yellowgreen""".split())
# What a colour property or attribute is given, up to the end of the declaration; a word in it that is not a
# member (``COLOURS.gold``) nor part of a name (``var(--accent)``) is read as a colour name.
VALUE = re.compile(r"\b(?:color|background(?:-color)?|fill|stroke|border(?:-[a-z]+)*|outline|stop-color)"
                   r"\s*[:=]\s*[\"']?([^;}\n\"']*)")
WORD = re.compile(r"(?<![.\w-])[A-Za-z]+(?![\w-])")


def rgb(hex_colour: str) -> tuple:
    value = hex_colour.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def colours(text: str) -> tuple[set, set, set]:
    """(hex literals, functional colours as (name, args), named colours) in ``text``.

    A hex literal is only a colour where it stands as one: an HTML entity (``&#39;``) or a URL fragment is
    not, and neither has six digits."""
    hexes = {match.upper() for match in HEX.findall(text) if len(match) in (4, 7, 9)}
    functional = {(name, re.sub(r"\s+", " ", args.strip())) for name, args in FUNCTIONAL.findall(text)}
    named = {word.lower() for value in VALUE.findall(text) for word in WORD.findall(value)
             if word.lower() in CSS_NAMES}
    return hexes, functional, named


SURFACES = {
    "served page": lambda: PAGE,
    "ring components": lambda: (STATIC / "ring_components.js").read_text(encoding="utf-8"),
    "monitor app.css": lambda: (STATIC / "app.css").read_text(encoding="utf-8"),
    "monitor app.js": lambda: (STATIC / "app.js").read_text(encoding="utf-8"),
    "monitor index.html": lambda: (STATIC / "index.html").read_text(encoding="utf-8"),
}


@pytest.mark.parametrize("surface", sorted(SURFACES))
def test_every_colour_drawn_is_one_of_the_eight(surface):
    hexes, functional, named = colours(SURFACES[surface]())
    assert hexes <= EIGHT, sorted(hexes - EIGHT)
    eight = {rgb(value) for value in EIGHT}
    for name, args in functional:
        assert name in ("rgb", "rgba"), (name, args)
        channels = tuple(int(part) for part in re.split(r"[\s,/]+", args)[:3])
        assert channels in eight, (name, args)
    assert not named, sorted(named)


def test_the_colour_reader_sees_what_it_is_meant_to():
    """The check above is idle if it finds nothing: read a sample that has one of each."""
    hexes, functional, named = colours('a { color: red; background: #fff; border: 1px solid rgb(0 0 0/.18) }'
                                       ' <path fill="green"> &#39; #1b2c56')
    assert hexes == {"#FFF", "#1B2C56"}
    assert functional == {("rgb", "0 0 0/.18")}
    assert named == {"red", "green"}
    # And the surfaces it checks are not empty of colour: every one of them names at least one of the eight.
    for surface, read in SURFACES.items():
        if surface not in ("monitor app.js", "monitor index.html"):
            assert colours(read())[0] & EIGHT, surface


def test_the_logo_is_the_readmes_spiral():
    hero = (ROOT / "docs/assets/readme/hero.svg").read_text(encoding="utf-8")
    spiral = re.search(r'SPIRAL = "([^"]+)"', RING_COMPONENTS).group(1)
    assert spiral in re.findall(r'\bd="([^"]+)"', hero)


def test_the_components_are_written_into_the_page_and_fetch_nothing():
    assert "/*@RING_COMPONENTS@*/" not in PAGE and RING_COMPONENTS in PAGE
    assert "root.MultivacRsiUI = " in PAGE
    for text in (PAGE, RING_COMPONENTS):
        assert "http://" not in text and "https://" not in text and "src=" not in text
    assert "fetch(" not in RING_COMPONENTS
    # Words reach the page as text: the components never hand a row's words to the HTML parser.
    assert re.findall(r"\.innerHTML\s*=\s*([^;]+);", RING_COMPONENTS) == ['"<svg></svg>"']


def test_a_chart_reaches_the_page_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    leaking = {"status": "ok", "metric": "accuracy", "direction": "maximize", "total_tokens": 10, "points": [
        {"index": 1, "kind": "candidate", "stack_tokens": 5, "score": 0.5, "best": 0.5, "improved": True,
         "label": "used " + SECRET, "rationale": "because " + SECRET, "changed_surface": ["a/" + SECRET]}],
        "pending": [], "layers": [{"layer": 1, "decision": "keep", "note": "kept " + SECRET}]}
    monkeypatch.setattr(runs_web, "chart", lambda _run: leaking)
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, body = fetch(running.url + "api/run/web-demo")
    finally:
        running.stop()
    assert status == 200
    text = json.dumps(body["chart"], ensure_ascii=False)
    assert SECRET not in text and text.count("[REDACTED]") == 4
    # Only words change: numbers, keys and the shape are the chart's.
    point = body["chart"]["points"][0]
    assert (point["score"], point["stack_tokens"], point["improved"]) == (0.5, 5, True)
    assert set(point) == set(leaking["points"][0])


def test_shown_chart_leaves_what_is_not_a_word_alone():
    value = {"status": "ok", "points": [{"score": 1.5, "improved": None, "tags": ["x", 2]}], "total_tokens": 7}
    assert shown_chart(value, secrets=[]) == value


def test_the_run_answer_carries_its_token_cap(tmp_path):
    run = a_run(tmp_path / "runs")
    spec = json.loads((run / "task_spec.json").read_text(encoding="utf-8"))
    (run / "task_spec.json").write_text(json.dumps({**spec, "budget": {"llm_tokens": 13_000_000}}), encoding="utf-8")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, body = fetch(running.url + "api/run/web-demo")
    finally:
        running.stop()
    assert status == 200 and body["token_limit"] == 13_000_000


def test_the_page_reaches_the_conversation_from_a_card_and_from_a_run():
    for marker in ('data-view="runs"', 'id="overview"', 'id="view-run"', "api/overview", "api/activity/",
                   'data-act="conversation"', "new MultivacRsiUI.Conversation(", "since=${conv.gen}"):
        assert marker in PAGE, marker
    # The tasks view asks again until the worker has a roll-up instead of drawing an empty one.
    assert "if (!data.ready)" in PAGE and "setTimeout(loadTasks" in PAGE


# A DOM just large enough for the components: elements with attributes, children, classes and text.
DOM_SHIM = r"""
class El {
  constructor(tag, ns) { this.tagName = tag; this.namespaceURI = ns || "html"; this.attrs = {}; this.children = [];
    this.parentNode = null; this.className = ""; this.textContent = ""; this.dataset = {}; this.style = {
      props: {}, setProperty(k, v) { this.props[k] = v; } }; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  appendChild(c) { if (c.parentNode) c.parentNode.removeChild(c); c.parentNode = this; this.children.push(c); return c; }
  insertBefore(c, ref) { if (c.parentNode) c.parentNode.removeChild(c); c.parentNode = this;
    const i = ref ? this.children.indexOf(ref) : -1; if (i < 0) this.children.push(c); else this.children.splice(i, 0, c); return c; }
  removeChild(c) { this.children = this.children.filter(o => o !== c); c.parentNode = null; return c; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  replaceWith(n) { const p = this.parentNode, i = p.children.indexOf(this); if (n.parentNode) n.parentNode.removeChild(n);
    p.children[i] = n; n.parentNode = p; this.parentNode = null; }
  get firstChild() { return this.children[0] || null; }
  get classList() { const el = this; return {
    contains: c => el.className.split(" ").includes(c),
    toggle: (c, on) => { const s = new Set(el.className.split(" ").filter(Boolean)); if (on) s.add(c); else s.delete(c);
                         el.className = [...s].join(" "); } }; }
  set innerHTML(v) { this.children = []; if (v === "<svg></svg>") this.appendChild(new El("svg", "svg-namespace")); }
  addEventListener() {}
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
  querySelectorAll(sel) { return this.all().slice(1).filter(e => sel.startsWith(".") && e.classList.contains(sel.slice(1))); }
}
globalThis.document = { createElement: t => new El(t), createElementNS: (ns, t) => new El(t, ns) };
"""

DASH_PROBE = r"""
const UI = globalThis.MultivacRsiUI, out = {};
const dot = svg => svg.all().filter(e => e.tagName === "circle").map(e => e.getAttribute("stroke-dasharray"));
for (const how of ["recorded", "inferred"]) {
  const place = { block: "change", how_known: how, position: "change" };
  const big = new El("svg", "svg-namespace"), small = new El("svg", "svg-namespace");
  UI.ring(big, { ring: place, lap: 2, laps: [] });
  UI.miniRing(small, place, 2);
  const stream = new El("div");
  const where = how === "recorded" ? { position: "change", how_known: "recorded", round: 2 } : {};
  new UI.Conversation(stream).apply({ gen: 1, full: true, rows_upsert: [{ id: "r1", row: {
      kind: "agent_text", name: "say", started_at: "2026-11-21T19:00:00Z", where, output: { text: "hello" } } }],
    removed: [], inferred: how === "inferred" ? { r1: { block: "change", inferred: true } } : {} });
  const row = stream.children.find(e => e.dataset.id === "r1");
  out[how] = { ring: dot(big), mini: dot(small),
               ring_words: big.all().map(e => e.textContent).filter(Boolean),
               gutter: row.children[0].className,
               tags: row.all().filter(e => e.className === "tag").map(e => e.textContent),
               divider: stream.children.filter(e => e.classList.contains("divider")).map(e => e.textContent) };
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_an_inferred_place_is_drawn_dashed_and_named_and_a_recorded_one_is_not(tmp_path):
    """The manual promises a view draws an inferred place apart from a recorded one. The page does it three
    ways, and each is checked by drawing it: the ring's dot and the card's mini-ring dot are dashed only when
    inferred, and a conversation row's gutter is the dashed one (``.gutter.inf``) with the word "inferred"."""
    script = tmp_path / "probe.js"
    script.write_text(DOM_SHIM + RING_COMPONENTS + DASH_PROBE, encoding="utf-8")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    drawn = json.loads(done.stdout)
    recorded, inferred = drawn["recorded"], drawn["inferred"]
    assert recorded["ring"] == [None] and recorded["mini"] == [None], recorded
    assert inferred["ring"] == ["3 3"] and inferred["mini"] == ["2.4 2.4"], inferred
    assert "inferred from the tool call" in inferred["ring_words"]
    assert "recorded by the platform" in recorded["ring_words"]
    assert inferred["gutter"] == "gutter inf" and recorded["gutter"] == "gutter"
    assert inferred["tags"] == ["inferred change"] and recorded["tags"] == []
    assert inferred["divider"] == ["change · inferred"] and recorded["divider"] == ["lap 2 · change"]
    # And the class the row carries is the one the page dashes.
    assert ".stream .gutter.inf { background: none; border-left: 2px dashed var(--c); }" in PAGE


def test_no_manual_wording_reaches_the_new_pictures_or_the_feed():
    """A decision of the ring plan: nothing in the conversation, the ring or the feed calls a step "manual"
    (or 人工, or done "by hand"); a place is recorded, matched, inferred or unknown, and that is all it says."""
    feed = (ROOT / "src/multivac_rsi/activity/feed.py").read_text(encoding="utf-8")
    for name, text in (("ring_components.js", RING_COMPONENTS), ("feed.py", feed)):
        found = re.findall(r"manual|by hand|\u4eba\u5de5", text, flags=re.IGNORECASE)
        assert found == [], (name, found)
    # The check reads what it means to: a sample with each word is caught.
    assert len(re.findall(r"manual|by hand|\u4eba\u5de5", "Manual step, by hand, \u4eba\u5de5", flags=re.IGNORECASE)) == 3
