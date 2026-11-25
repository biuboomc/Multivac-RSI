"""An evaluated session is told the same context its own server was started on.

A weights configuration states the candidate's serving conditions more than
once: the server's own arguments or its ``serve`` block, the transport's
declared bound, and the environment the evaluated sessions are given. Nothing
reconciles them. A session told a 131072 window whose server was brought up on
40960 does not fail at launch -- it fails per request, deep into an evaluation,
and the run records a score for a candidate that answered under conditions
nobody declared.

What this file reaches, and what it does not. It reads the committed
configurations only. A fragment applied at launch can move either side after
the committed file was checked -- 17 fragments under ``examples/config_fragments``
touch this key group, and ``driver_service_managed_sglang.json`` sets a context
outright -- so a green run here says the committed files agree, never that a run
is protected. The guard's end state is where the merged configuration is
visible, beside the other launch checks; this is the part that can be asserted
without one.

The pairing is read structurally rather than by path: one evaluation block holds
``session`` beside the candidate's server, so the two found in one mapping
belong to each other. A configuration also states the Agent's own driver
session, with its own larger window, and that one is deliberately compared with
nothing -- a file-wide scan for these keys reports those two as a disagreement,
which is how this check was first written and why it is not written that way.

The quantity is written more than one way in this repository, so what is
reached is pinned below rather than assumed: fourteen committed configurations
bring up a candidate server, two of them state an evaluated session beside it,
and the other twelve are listed with the reason they are not reached. Five of
those twelve arrived with the WildClawBench acceptance rows, and four of the
five leave again when the two ``smoke_accept_*`` commits are dropped at merge
-- the note under the set says what that leaves behind. The pin is
a set of pairs rather than a count, because a count stays green when one
configuration loses a comparison while another gains one; and the enumeration
is there beside it because a configuration this check cannot reach adds no
comparison at all, so it moves neither the count nor the set.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"

#: The session environment variable, and what it has to agree with.
CONTEXT = "RSI_DSH_CONTEXT_WINDOW"
CAP = "RSI_MAX_TOKENS"

#: Which comparisons the committed configurations admit today -- the set, not
#: the count. A count stays green when one configuration loses a comparison
#: while another gains one, which is the swap most worth seeing.
#:
#: ``aisle_pka_estimation_self_weights.json`` joined the set the way a
#: configuration is supposed to: the same shape as the colour one -- a
#: ``candidate_service`` whose ``server_args`` carry ``--max-model-len``, and an
#: evaluated ``session`` in the same mapping -- so both sides of both
#: quantities are stated and the check reaches them. Measured, not assumed:
#: the sessions are told 131072 and 32768 and the server and transport enforce
#: 131072 and 32768.
EXPECTED_COMPARISONS = {("aisle_color_001_self_weights.json", CONTEXT),
                        ("aisle_color_001_self_weights.json", CAP),
                        ("aisle_pka_estimation_self_weights.json", CONTEXT),
                        ("aisle_pka_estimation_self_weights.json", CAP)}

#: Configurations that bring up a candidate server this check does not reach,
#: each for a stated reason. Listed rather than skipped: a new configuration
#: landing in here is exactly the case the pin exists to notice.
#:
#: * the two ``self_osworld_*`` configurations state the serving conditions in a
#:   ``serve`` block, with ``serve.context``, and keep their ``RSI_*`` at
#:   ``agent/env`` -- the Agent's own session rather than an evaluated one, so
#:   there is no evaluated session to reconcile with. Correct to find no pair.
#: * the five ``*aime26*`` configurations reach their candidate through harbor's
#:   token sampling proxy, and their ``serve`` blocks state neither a context
#:   nor any ``server_args``: cpu, environment, gpu, image, mem_gb, port,
#:   python, ready_timeout_s, triton_cache_manager, in four of the five an
#:   input_modalities, and nothing further. That is by design and not an
#:   omission: the harbor-weights plugin brings the server up itself, passing
#:   ``--max-model-len`` from ``proxy.max_context`` and then appending
#:   ``serve.server_args`` (``harbor_weights.py:649``). So the served window
#:   there is declared once, in ``proxy.max_context``, and the proxy's own bound
#:   is derived from that same number -- the principle this configuration
#:   already relies on for the cap, which the platform reads out of
#:   ``candidate_transport.options.max_output_tokens`` instead of copying it.
#:   What stops a comparison in those five is therefore not an undeclared
#:   window but a missing second side: they state no evaluated-session
#:   environment beside the server, so the committed file holds no independent
#:   statement of the window to compare the declared one against. The nearest
#:   candidate is ``proxy.max_prompt``, whose relation to the other two is the
#:   one warned about below, so that extension starts as a finding rather than
#:   as a green check -- and half of it already exists inside the plugin:
#:   ``harbor_harness_backend.py:111-112`` refuses a sampling bound whose
#:   ``max_tokens`` ceiling reaches ``max_context``, so that a prompt still fits.
#:
#: * ``wildclawbench_openclaw_weights_27b.json`` is the same shape as the two
#:   ``self_osworld_*`` above -- measured, not assumed: the same fourteen
#:   ``serve`` keys, a ``serve.context`` of 65536 that ``_served_context``
#:   reads, no ``session`` beside the server, and both ``RSI_*`` at
#:   ``agent/env``, which is the Agent's own session rather than an evaluated
#:   one. The evaluated sessions' own bound is stated once, as
#:   ``options.model_max_tokens``, and not as a session environment, so the
#:   committed file holds no second statement to reconcile the served window
#:   against. Correct to find no pair.
#: * the four ``smoke_accept_1[5-8]_wildclaw_*`` configurations bring up no
#:   server at all. What this check finds in them is a reduction patch
#:   fragment -- ``evaluation.options.serve`` carrying ``queue_timeout_s`` and
#:   nothing else -- merged onto the configuration above at launch;
#:   ``_served_context`` reads ``None`` from it, so it states no window and
#:   could not be compared with one. They are listed rather than taught
#:   because a one-key fragment is not a declaration, and listed rather than
#:   quietly excluded because ``_server`` accepts any ``serve`` mapping, which
#:   is what makes this check hard to slip past and is worth keeping.
#:
#: Two of those five entries are merge properties, in the same way the layered
#: sweep's count is: dropping the two ``smoke_accept_*`` commits at merge takes
#: the four fragment configurations out of ``declaring``, and ``stale`` then
#: turns this check red until those four names are dropped from the set as
#: well. That leaves ten declaring, two reached and eight listed. The
#: ``wildclawbench_openclaw_weights_27b.json`` entry stays either way.
#:
#: Whoever writes that extension should know that the relation it looks like it
#: could use is not an invariant. ``proxy.max_prompt`` against
#: ``proxy.max_context`` minus ``proxy.fixed.max_tokens`` is exact in
#: ``*_27b_self`` (131072 - 32768 = 98304) and off by one in the other three
#: (65536 - 4096 = 61440 against a stated 61439), so an exact subtraction turns
#: three committed configurations red the day it lands, and nobody has said
#: which of the two spellings is the deliberate one.
UNREACHED_SERVERS = {"rsibench_aime26_configured.json",
                     "rsibench_aime26_harness_27b_self.json",
                     "rsibench_aime26_harness_configured.json",
                     "rsibench_aime26_weights_27b_self.json",
                     "self_osworld_harness_27b.json",
                     "self_osworld_weights_27b.json",
                     "val_aime26_two_inference_libraries.json",
                     "wildclawbench_openclaw_weights_27b.json",
                     "smoke_accept_15_wildclaw_layer2_data27b_deepseek_dsh.json",
                     "smoke_accept_16_wildclaw_layer2_data27b_gemini_opencode.json",
                     "smoke_accept_17_wildclaw_layer2_data27b_gpt_codex.json",
                     "smoke_accept_18_wildclaw_layer2_data27b_sonnet_claudecode.json"}

SERVER_KEYS = ("candidate_service", "serve")


def _server(block):
    """The candidate's server declaration, written either way."""
    for key in SERVER_KEYS:
        value = block.get(key)
        if isinstance(value, dict):
            return value
    return None


def _served_context(block):
    """The context the candidate's own server is brought up on."""
    service = _server(block)
    if service is None:
        return None
    args = service.get("server_args")
    items = [str(item) for item in args] if isinstance(args, list) else []
    if "--max-model-len" in items:
        index = items.index("--max-model-len")
        return items[index + 1] if index + 1 < len(items) else None
    for key in ("context", "max_model_len"):
        value = service.get(key)
        if isinstance(value, int):
            return str(value)
    return None


def _declared_cap(block):
    """The completion cap declared for the candidate, where one is declared."""
    transport = block.get("candidate_transport")
    options = transport.get("options") if isinstance(transport, dict) else None
    value = options.get("max_output_tokens") if isinstance(options, dict) else None
    return str(value) if isinstance(value, int) else None


def _blocks(document, predicate):
    found = []

    def walk(node):
        if isinstance(node, dict):
            if predicate(node):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    return found


def evaluated_pairs(document):
    """Every mapping that holds an evaluated session beside its own server."""
    return _blocks(document, lambda node: isinstance(node.get("session"), dict)
                   and _server(node) is not None)


def declares_a_server(document):
    """Whether this configuration brings up a candidate server at all."""
    return bool(_blocks(document, lambda node: _server(node) is not None))


def _stated(block):
    """``{variable: (what the session is told, what is enforced)}``."""
    environment = block["session"].get("environment")
    environment = environment if isinstance(environment, dict) else {}
    enforced = {CONTEXT: _served_context(block), CAP: _declared_cap(block)}
    return {name: (None if environment.get(name) is None else str(environment[name]),
                   enforced[name])
            for name in (CONTEXT, CAP)}


def disagreements(document):
    """``(variable, what the session is told, what is enforced)`` where they differ."""
    return [(name, told, against)
            for block in evaluated_pairs(document)
            for name, (told, against) in _stated(block).items()
            if told is not None and against is not None and told != against]


def compared(document):
    """The variables this document actually got compared on."""
    return [name for block in evaluated_pairs(document)
            for name, (told, against) in _stated(block).items()
            if told is not None and against is not None]


def half_stated(document):
    """``(variable, which side is missing)`` for a pair that states only one."""
    return [(name, "the session is told nothing" if told is None else "nothing enforces it")
            for block in evaluated_pairs(document)
            for name, (told, against) in _stated(block).items()
            if (told is None) != (against is None)]


def _configurations():
    for path in sorted(CONFIGS.glob("*.json")):
        try:
            yield path, json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue


def test_no_evaluated_session_is_told_a_window_its_server_was_not_given():
    bad = ["%s: sessions are given %s=%s while what is enforced is %s"
           % (path.name, name, told, against)
           for path, document in _configurations()
           for name, told, against in disagreements(document)]
    assert not bad, "\n".join(bad)


def test_a_pair_states_both_sides_of_a_quantity_or_neither():
    # The comparison is skipped where one side is missing, so a pair stating
    # only one half would pass every assertion above without being checked.
    bad = ["%s: %s is stated on one side only -- %s" % (path.name, name, missing)
           for path, document in _configurations()
           for name, missing in half_stated(document)]
    assert not bad, "\n".join(bad)


def test_what_this_check_reaches_is_pinned_and_not_assumed():
    made = {(path.name, name) for path, document in _configurations()
            for name in compared(document)}
    gained = sorted(made - EXPECTED_COMPARISONS)
    lost = sorted(EXPECTED_COMPARISONS - made)
    message = []
    if gained:
        message.append("newly compared, which is good news that has to be recorded: "
                       + str(gained) + " -- add these to EXPECTED_COMPARISONS")
    if lost:
        message.append("no longer compared: " + str(lost) + " -- a configuration stopped "
                       "stating one of the two sides, or the pairing stopped reaching it. "
                       "Find out which before editing this set; a comparison that quietly "
                       "disappears is the failure this pin exists for")
    assert not message, "\n".join(message)


def test_every_candidate_server_is_either_reached_or_listed_as_unreached():
    # A new configuration whose server this check cannot reach is invisible to
    # every assertion above: it adds no comparison, so no count and no set
    # moves. This is the one that turns red for it.
    reached = {path.name for path, document in _configurations() if compared(document)}
    declaring = {path.name for path, document in _configurations() if declares_a_server(document)}
    unaccounted = sorted(declaring - reached - UNREACHED_SERVERS)
    stale = sorted(UNREACHED_SERVERS - declaring)
    message = []
    if unaccounted:
        message.append(
            str(unaccounted) + " brings up a candidate server that this check does not reach. "
            "Either teach _served_context and the pairing the shape it uses, or add it to "
            "UNREACHED_SERVERS with the reason it cannot be reconciled -- do not leave it "
            "silently outside, which is the state this check was written to end")
    if stale:
        message.append(str(stale) + " is listed as unreached but no longer declares a server; "
                                    "drop it from UNREACHED_SERVERS")
    assert not message, "\n".join(message)


def test_the_check_bites_when_the_two_are_moved_apart():
    path = CONFIGS / "aisle_color_001_self_weights.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert not disagreements(document) and not half_stated(document)
    pair = evaluated_pairs(document)[0]
    args = [str(item) for item in pair["candidate_service"]["server_args"]]
    args[args.index("--max-model-len") + 1] = "40960"
    pair["candidate_service"]["server_args"] = args
    assert (CONTEXT, "131072", "40960") in disagreements(document)
    pair["candidate_transport"]["options"]["max_output_tokens"] = 8192
    assert (CAP, "32768", "8192") in disagreements(document)
    # And the half-stated mouth of the same hole.
    del pair["candidate_transport"]["options"]["max_output_tokens"]
    assert (CAP, "nothing enforces it") in half_stated(document)
    assert CAP not in compared(document)
