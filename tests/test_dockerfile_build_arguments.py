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
land in an image's history by exactly the same mechanism; whether a value is an address cannot be
decided by reading the Dockerfile, so they are left to the gate in the build scripts, which reads
the built image against the site's real values.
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
PROXY_ASSIGNMENT = re.compile(
    r"(?i)\b(?:http|https|ftp|all)_proxy\s*=\s*[\"']?\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")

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
TRACKED_DOCKERFILES, UNDER_DOCKER = 18, 16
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
RUN http_proxy="$PIP_PROXY" pip install nothing
ENV HTTPS_PROXY=${EGRESS}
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
    assert sorted(set(set_from_ours)) == ["EGRESS", "PIP_PROXY"], set_from_ours
    assert what_it_takes(ALLOWED_SAMPLE) == ([], [])
    # And the predefined arguments are not the fault: a build that declares them and uses them is
    # the shape this test exists to send people to.
    predefined = "ARG BASE\nFROM ${BASE}\nRUN http_proxy=$http_proxy pip install nothing\n"
    assert what_it_takes(predefined) == ([], [])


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
