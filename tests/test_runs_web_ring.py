"""The run console's pictures: the README's eight colours and no others, its own logo, nothing fetched, and
nothing an Agent wrote reaching the page unredacted.

The components (``monitoring/static/ring_components.js``) are one file both the console and any other page
load; the console writes it into its page, so every check on the served page covers them too.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from rsiplat import runs_web
from rsiplat.runs_web import PAGE, RING_COMPONENTS, serve, shown_chart
from tests.test_runs_web import a_run, fetch

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/rsiplat/monitoring/static"
EIGHT = {"#1B2C56", "#243D6C", "#4D7298", "#93A8C7", "#B5D2EC", "#C89F32", "#F2C94C", "#F3EAD0"}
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
    assert "root.MultivacUI = " in PAGE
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
                   'data-act="conversation"', "new MultivacUI.Conversation(", "since=${conv.gen}"):
        assert marker in PAGE, marker
    # The tasks view asks again until the worker has a roll-up instead of drawing an empty one.
    assert "if (!data.ready)" in PAGE and "setTimeout(loadTasks" in PAGE
