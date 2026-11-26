"""Which build arguments a Dockerfile in this repository may take, and the one that travels.

Docker leaves its own predefined proxy arguments out of the history it records: a build that
reaches a package mirror through ``--build-arg http_proxy=...`` produces an image whose metadata
says nothing about where that proxy is. A build argument we declare ourselves gets no such
treatment -- its value is written into the image, and from there into every copy anybody pulls.

Measured on 2026-11-22 against agent runner ``@sha256:63dddabe``: four CPU task images built from
it, three passing the proxy through the predefined arguments and one (``fsrec``) declaring
``ARG PIP_PROXY`` and setting it on its RUN line. The three carried none of this deployment's
values; the fourth carried the proxy's address and its authority, and was refused before it could
be pushed. The same sweep over that machine's 106 tagged images found 26 carrying an address this
way, among them every CPU task image that had already been pushed.

This test reads Dockerfiles. It builds nothing and reaches no daemon, so it cannot see what ends
up in an image -- the build scripts check the built image itself, which is the only place the
result can be confirmed. What this one can do is refuse the shape before anything is built, in
the suite, where it costs nothing.

What it deliberately does not cover: a build argument of ours carrying some other address, such
as the ``APT_MIRROR`` and ``PIP_INDEX`` arguments the two harness environment images take. Those
land in an image's history by exactly the same mechanism, and whether such a value is an address
cannot be decided by reading the Dockerfile -- the argument is declared here and its value
arrives at build time. They are left to the gate in the build scripts, which reads the built
image against the site's real values, and to ``scripts/site_leak_check.py``, which reads the
committed files against the same values.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: The proxy variables docker accepts as predefined build arguments: passed with --build-arg,
#: honoured by the build, and kept out of the history it records. Case does not matter to docker.
PREDEFINED_PROXY_ARGUMENTS = frozenset({
    "http_proxy", "https_proxy", "ftp_proxy", "no_proxy", "all_proxy",
})

ARGUMENT = re.compile(r"^\s*ARG\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
INSTRUCTION = re.compile(r"^\s*(?:RUN|ENV)\b", re.M)
#: A proxy variable being given the value of something else -- ``http_proxy="$PIP_PROXY"`` on a RUN
#: line, ``HTTP_PROXY=${RSI_HTTP_PROXY}`` in an ENV. Keyed on the shape rather than on the name of
#: the argument, because an argument called EGRESS or MIRROR used this way does the same thing.
#:
#: ``no_proxy`` belongs here too, and was missing until 2026-11-23: it was in the predefined set
#: above but not in this alternation, so ``ENV no_proxy=${OURS}`` read as nothing. What it
#: carries is a list of the hosts and ranges a deployment does not proxy, which is a map of that
#: deployment's inside -- as much worth keeping out of an image as the proxy's own address.
PROXY_ASSIGNMENT = re.compile(
    r"(?i)\b(?:http|https|ftp|all|no)_proxy\s*=\s*[\"']?\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")
#: The same variables given a literal value instead of an argument of ours. The pattern above
#: requires a ``$`` and so cannot see this at all. ``scripts/site_leak_check.py`` would refuse a
#: committed file carrying this deployment's real proxy, by value and by shape, which is the
#: stronger check of the two -- but it is a different gate, run at a different moment, and a
#: clause here costs one line. The value is captured without ``$``, so ``ENV http_proxy=${X}``
#: and ``ALL_PROXY=""`` both capture nothing and are counted as nothing.
PROXY_LITERAL = re.compile(
    r"(?i)\b(?:http|https|ftp|all|no)_proxy\s*=\s*[\"']?([^\s\"';$\\]*)")
#: What a literal proxy assignment may name without naming anybody's host: loopback, and the
#: namespaces reserved for documentation and testing, which RFC 2606 and RFC 6761 guarantee can
#: never be delegated to anyone. Anything else is a host, and a host written into a Dockerfile
#: travels with every image built from it.
NOT_AN_ADDRESS = frozenset({"localhost", "127.0.0.1", "::1"})
#: Written as suffixes with a leading dot and matched on that boundary, so that a longer
#: registrable domain which merely ends in the same characters is still read as somebody's
#: host rather than as a reserved name.
#:
#: RFC 2606 reserves two further second-level names beside the one listed here, and they are
#: left out on purpose: ``scripts/site_leak_check.py`` recognises only this one as a
#: documentation form, so naming the others would make this file fail that check -- which an
#: earlier draft of this very comment did, by spelling out an example of a name that is NOT
#: reserved. Leaving them out only ever makes this clause refuse more, which is the safe
#: direction for it to be wrong in.
RESERVED_NAMESPACES = (".example", ".invalid", ".test", ".localhost", ".example.com")
#: How many literal proxy assignments all the tracked Dockerfiles hold, measured on
#: 2026-11-23: six, all of them in the three posttrain-evaluator files. Two name loopback
#: alone; the other four add ``.example``, which is reserved and so is not an address. Exact
#: rather than a floor: a seventh is not unsafe by itself, and that is the point -- somebody
#: has to look at it and say so here.
LITERAL_PROXY_ASSIGNMENTS = 6


def names_a_host(piece: str) -> bool:
    """Whether one entry of a proxy variable names somebody's host.

    A function rather than a set membership because the reserved namespaces are suffixes: any
    label under ``.example`` is reserved, and listing them is not possible.
    """
    if not piece or piece in NOT_AN_ADDRESS:
        return False
    for reserved in RESERVED_NAMESPACES:
        if piece == reserved.lstrip(".") or piece.endswith(reserved):
            return False
    return True

#: The files that still take a proxy as an argument of their own, and how many proxy variables
#: each one sets from it, as measured on 2026-11-23. This is a record of what is not fixed yet,
#: not permission: each of these writes the address of this deployment's proxy into the image it
#: builds, and the three here put it in ENV, so it is also set at run time in every container.
#: Listing them with their counts makes this test fail on a new one, and fail again when one of
#: these is fixed and this list is not brought along.
STILL_TAKING_A_PROXY = {
    "docker/posttrain-evaluator/Dockerfile": 4,
    "docker/posttrain-evaluator/Dockerfile.roll": 4,
    "docker/posttrain-evaluator/Dockerfile.roll-deps": 4,
}

#: What the walk reached when these numbers were measured. The file counts are exact because the
#: universe is the point: a glob or a filter that stops matching must fail here rather than pass
#: by reading nothing. The other two are floors on how much body the patterns were handed.
#: 19/17 since 2026-11-26: docker/wildclaw_openclaw/Dockerfile appeared, which
#: carries the WildClaw grader dependencies. It declares one argument (BASE, the
#: image it extends) and takes no proxy, so STILL_TAKING_A_PROXY does not move.
TRACKED_DOCKERFILES, UNDER_DOCKER = 19, 17
ARGUMENTS_DECLARED, INSTRUCTIONS_READ = 29, 39

#: A Dockerfile that does the forbidden thing both ways, kept here rather than taken from the
#: repository. The counts above say the walk read something; this says the patterns can still
#: recognise what they are for -- which the repository stops being able to show the day the three
#: files above are fixed, since from then on a pattern that matched nothing would look right.
FORBIDDEN_SAMPLE = """
ARG BASE
FROM ${BASE}
ARG PIP_PROXY=""
ARG EGRESS=""
ARG INSIDE=""
RUN http_proxy="$PIP_PROXY" pip install nothing
ENV HTTPS_PROXY=${EGRESS}
ENV no_proxy=${INSIDE}
"""
ALLOWED_SAMPLE = """
ARG BASE
FROM ${BASE}
RUN pip install nothing
ENV PIP_NO_CACHE_DIR=1
"""


def tracked_dockerfiles() -> list:
    """Every tracked file whose name holds ``Dockerfile``, anchored on what git has rather than
    on a list kept up to date by hand. The same anchor as ``tests/test_product_name.py``."""
    listing = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"],
                             capture_output=True, text=True, check=True)
    return sorted(name for name in filter(None, listing.stdout.split("\0"))
                  if "Dockerfile" in name.rsplit("/", 1)[-1])


def body_of(relative: str) -> str:
    """The file with its comments taken out, so a documented build command cannot be read as one."""
    text = (REPO / relative).read_text(encoding="utf-8")
    return "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("#"))


def what_it_takes(body: str):
    """The two ways a Dockerfile body can take this deployment's proxy as an argument of its own:
    an argument named for a proxy, and a proxy variable given an argument of ours as its value."""
    declared = set(ARGUMENT.findall(body))
    ours = {name for name in declared if name.lower() not in PREDEFINED_PROXY_ARGUMENTS}
    named_for_a_proxy = sorted(name for name in ours if "proxy" in name.lower())
    set_from_ours = [name for name in PROXY_ASSIGNMENT.findall(body) if name in ours]
    return named_for_a_proxy, set_from_ours


def test_no_dockerfile_takes_this_deployments_proxy_as_an_argument_of_its_own():
    dockerfiles = tracked_dockerfiles()
    assert len(dockerfiles) == TRACKED_DOCKERFILES, (
        "%d tracked Dockerfiles, not the %d this was measured on: change the number on purpose, "
        "having looked at what appeared or went away" % (len(dockerfiles), TRACKED_DOCKERFILES))
    assert sum(1 for name in dockerfiles if name.startswith("docker/")) == UNDER_DOCKER

    declared_total = instructions_total = 0
    offending, reasons = {}, {}
    for relative in dockerfiles:
        body = body_of(relative)
        declared_total += len(set(ARGUMENT.findall(body)))
        instructions_total += len(INSTRUCTION.findall(body))
        named_for_a_proxy, set_from_ours = what_it_takes(body)
        if named_for_a_proxy or set_from_ours:
            offending[relative] = len(set_from_ours)
            reasons[relative] = (named_for_a_proxy, sorted(set(set_from_ours)))

    assert offending == STILL_TAKING_A_PROXY, (
        "a Dockerfile takes the proxy as a build argument of its own, which writes its value into "
        "the image: %r. Pass the proxy through docker's predefined http_proxy/https_proxy "
        "arguments instead, which docker keeps out of the recorded history. Known and unfixed: "
        "%r" % (reasons, sorted(STILL_TAKING_A_PROXY)))

    assert declared_total >= ARGUMENTS_DECLARED, (
        "%d ARG declarations read, fewer than the %d measured: this test is being handed less "
        "than it was written for" % (declared_total, ARGUMENTS_DECLARED))
    assert instructions_total >= INSTRUCTIONS_READ, (
        "%d RUN/ENV instructions read, fewer than the %d measured"
        % (instructions_total, INSTRUCTIONS_READ))


def test_the_two_shapes_are_still_recognised():
    """A control that does not depend on the repository holding an example of the fault."""
    named, set_from_ours = what_it_takes(FORBIDDEN_SAMPLE)
    assert named == ["PIP_PROXY"], named
    # INSIDE is reached only through the ``no_proxy`` alternation: drop it and this line fails.
    assert sorted(set(set_from_ours)) == ["EGRESS", "INSIDE", "PIP_PROXY"], set_from_ours
    assert what_it_takes(ALLOWED_SAMPLE) == ([], [])
    # And the predefined arguments are not the fault: a build that declares them and uses them is
    # the shape this test exists to send people to.
    predefined = "ARG BASE\nFROM ${BASE}\nRUN http_proxy=$http_proxy pip install nothing\n"
    assert what_it_takes(predefined) == ([], [])


def test_no_dockerfile_writes_an_address_into_a_proxy_variable():
    """A proxy variable given a literal value, which the pattern above cannot see."""
    literal, offending = 0, {}
    for relative in tracked_dockerfiles():
        for value in PROXY_LITERAL.findall(body_of(relative)):
            if not value:
                continue  # ``=${X}`` or ``=""``: nothing was written down
            literal += 1
            strays = [piece for piece in value.split(",") if names_a_host(piece)]
            if strays:
                offending.setdefault(relative, []).extend(strays)
    assert not offending, (
        "a Dockerfile writes a host into a proxy variable, which travels with every image built "
        "from it: %r. Pass it at build time through docker's predefined arguments instead"
        % offending)
    assert literal == LITERAL_PROXY_ASSIGNMENTS, (
        "%d literal proxy assignments, not the %d measured: one appeared or went away, and "
        "which it was has to be said here on purpose" % (literal, LITERAL_PROXY_ASSIGNMENTS))


def test_that_clause_can_tell_a_host_from_a_reserved_name():
    """The repository holds no offending assignment, so the clause above passes on it.

    It passes for two different reasons -- loopback, and the reserved ``.example`` -- and a
    predicate that returned False for everything would pass the same way. These arms disagree.

    Every literal here is a documentation form, because ``scripts/site_leak_check.py`` reads
    committed files and refuses a host name or an address that is not one. That is the right
    refusal and it caught this test when it was first written with a plausible-looking host in
    it; an mDNS ``.local`` name and a documentation address carry the true arms instead.
    """
    assert not names_a_host("localhost")
    assert not names_a_host("127.0.0.1")
    assert not names_a_host(".example")
    assert not names_a_host("mirror.inside.example")
    assert not names_a_host("anything.invalid")
    assert not names_a_host("mirror.example.com")
    assert not names_a_host("")
    # A name in a namespace that does resolve to somebody's machine, and an address.
    assert names_a_host("mirror.internal.local")
    assert names_a_host("10.0.0.1")


def test_each_cpu_task_image_documents_the_predefined_way_of_reaching_a_mirror():
    """The build command in each file's header is what somebody rebuilding these will copy."""
    dockerfiles = sorted((REPO / "docker/cpu_tasks").glob("*.Dockerfile"))
    assert len(dockerfiles) == 6, [path.name for path in dockerfiles]
    for path in dockerfiles:
        header = "\n".join(line for line in path.read_text(encoding="utf-8").split("\n")
                           if line.lstrip().startswith("#"))
        assert "--build-arg http_proxy=" in header and "--build-arg https_proxy=" in header, (
            "%s does not show the predefined proxy arguments in its build command" % path.name)
        assert not re.search(r"--build-arg\s+[A-Za-z_]*PROXY", header), (
            "%s documents a proxy build argument of its own" % path.name)


#: The tools layer's own gate. ``Dockerfile.tools`` installs the three clients that
#: ``multivac-rsi ssh`` and ``multivac-rsi layer ssh`` exec, and verifies them on the last line so
#: that neither of its two paths can produce a runner without them. Named here because nothing in
#: this repository read that line: four runner builds in a row were pushed without the layer, and
#: an Agent in a two-layer run found out by exec'ing a file that was not there. It is also the
#: whole mechanism behind one row of the table in ``docs/AGENT_RUNNER_IMAGE.md``, which would
#: become false the day somebody deleted the line, with every test still green.
TOOLS_RECIPE = "docker/agent-runner/Dockerfile.tools"
TOOLS_VERIFIED = ("ssh", "ssh-keygen", "rsync")


def test_the_tools_recipe_verifies_what_it_installed_whichever_path_it_took():
    assert TOOLS_RECIPE in tracked_dockerfiles(), (
        "%s is not a tracked Dockerfile any more: this rule is about that file, so move it or "
        "drop it on purpose" % TOOLS_RECIPE)
    body = body_of(TOOLS_RECIPE)
    assert "command -v" in body, (
        "%s no longer verifies anything it installed. That check is why a build with no ssh in it "
        "fails instead of being pushed and discovered by an Agent." % TOOLS_RECIPE)
    for tool in TOOLS_VERIFIED:
        assert tool in body, "%s does not name %s any more" % (TOOLS_RECIPE, tool)
    # Both paths must reach it: the check comes after the branch closes, not inside one arm.
    assert "OFFLINE" in body, "%s no longer has the offline path" % TOOLS_RECIPE
    # `fi` as a token rather than as a substring: a word containing those two letters further
    # down the body ("verify", "Dockerfile") would otherwise move this anchor, and the check
    # would quietly stop being about where the branch closes.
    branches = [match.end() for match in re.finditer(r"(?m)^\s*fi\b", body)]
    assert branches, (
        "%s no longer closes a shell branch, so there is no 'after the branch' to be in"
        % TOOLS_RECIPE)
    verified = body.rfind("command -v")
    assert verified > branches[-1], (
        "%s verifies its tools inside one branch of the OFFLINE test rather than after it, so the "
        "other branch can produce a runner with no ssh in it" % TOOLS_RECIPE)
    # And each path must actually install something, or the check is the only thing left.
    assert "apt-get install" in body, "%s no longer installs anything with apt" % TOOLS_RECIPE
    assert "dpkg -i" in body, "%s no longer installs the pre-fetched archives" % TOOLS_RECIPE
