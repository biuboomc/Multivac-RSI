"""An evaluated session is told the same context its own server was started on.

A weights configuration states the candidate's serving conditions three times
over: the server's own arguments, the transport's declared bound, and the
environment the evaluated sessions are given. Nothing reconciles them. A
session told a 131072 window whose server was brought up on 40960 does not
fail at launch -- it fails per request, deep into an evaluation, and the run
records a score for a candidate that was answering under conditions nobody
declared.

The pairing is read structurally rather than by path: one evaluation block
holds ``session`` beside ``candidate_service``, so the session and the server
found in one mapping belong to each other. A configuration also states the
Agent's own driver session elsewhere, with its own larger window, and that one
is deliberately not compared with anything here -- a file-wide scan for these
keys reports those two as a disagreement, which is how this check was first
written and why it is not written that way.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"

#: The session environment, and the place the same quantity is enforced.
PAIRS = (("RSI_DSH_CONTEXT_WINDOW", "the context its server was started on"),
         ("RSI_MAX_TOKENS", "the completion cap its transport declares"))


def _served_context(service):
    """``--max-model-len`` out of a server's own argument list."""
    args = service.get("server_args") if isinstance(service, dict) else None
    args = args if isinstance(args, list) else []
    items = [str(item) for item in args]
    if "--max-model-len" not in items:
        return None
    index = items.index("--max-model-len")
    return items[index + 1] if index + 1 < len(items) else None


def _declared_cap(transport):
    if not isinstance(transport, dict):
        return None
    options = transport.get("options")
    options = options if isinstance(options, dict) else {}
    value = options.get("max_output_tokens")
    return str(value) if isinstance(value, int) else None


def evaluated_pairs(document):
    """Every mapping that holds an evaluated session beside its own server."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("session"), dict) and isinstance(node.get("candidate_service"), dict):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    return found


def disagreements(document):
    """``(environment variable, what the session is told, what is enforced)``."""
    out = []
    for block in evaluated_pairs(document):
        environment = block["session"].get("environment")
        environment = environment if isinstance(environment, dict) else {}
        enforced = {"RSI_DSH_CONTEXT_WINDOW": _served_context(block["candidate_service"]),
                    "RSI_MAX_TOKENS": _declared_cap(block.get("candidate_transport"))}
        for name, _ in PAIRS:
            told = environment.get(name)
            against = enforced[name]
            if told is None or against is None:
                continue
            if str(told) != str(against):
                out.append((name, str(told), str(against)))
    return out


def _configurations():
    for path in sorted(CONFIGS.glob("*.json")):
        try:
            yield path, json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue


def test_no_evaluated_session_is_told_a_window_its_server_was_not_given():
    bad = []
    for path, document in _configurations():
        for name, told, against in disagreements(document):
            bad.append("%s: sessions are given %s=%s while %s is %s"
                       % (path.name, name, told, name, against))
    assert not bad, "\n".join(bad)


def test_the_check_is_not_vacuous():
    # A guard that finds nothing to compare passes on every configuration,
    # including the ones nobody has looked at.
    covered = [path.name for path, document in _configurations() if evaluated_pairs(document)]
    assert covered, "no committed configuration pairs an evaluated session with its own server"


def test_the_check_bites_when_the_two_are_moved_apart():
    path = CONFIGS / "aisle_color_001_self_weights.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert not disagreements(document)
    pair = evaluated_pairs(document)[0]
    args = [str(item) for item in pair["candidate_service"]["server_args"]]
    args[args.index("--max-model-len") + 1] = "40960"
    pair["candidate_service"]["server_args"] = args
    assert ("RSI_DSH_CONTEXT_WINDOW", "131072", "40960") in disagreements(document)
    pair["candidate_transport"]["options"]["max_output_tokens"] = 8192
    assert ("RSI_MAX_TOKENS", "32768", "8192") in disagreements(document)
