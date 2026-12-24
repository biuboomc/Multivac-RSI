"""Report tracked files that carry a value from a local site profile.

The repository's own test asserts this for the checkout it lives in. A push is
the moment it matters, and the checkouts that can push are not all on a branch
that has the test: six of them on this machine carry the deployment's root path
in more than a hundred files each, because they predate the history scrub. So
the check is a script a git hook can run from any checkout, on any branch,
whether or not that branch has the test.

Usage:
    python3 scripts/site_leak_check.py [REPO] [--quiet]
    python3 scripts/site_leak_check.py [REPO] --history REV [REV ...]

With --history it reads the commits those revisions reach instead of the
working tree, which is what a push actually publishes.

Exit status is 1 when a tracked file carries a site value, 0 otherwise -- and 1
when no profile could be found on a machine that looks like a deployment,
because a check that approves everything it was unable to look at is worse than
no check. See ``find_profiles`` for how that is told apart from a machine which
genuinely has no site values, where 0 is the right answer.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

#: An example site profile is committed on purpose: it documents the fields.
COMMITTED = {"example.json"}
BINARY_SUFFIXES = {".whl", ".png", ".jpg", ".jpeg", ".gz", ".tgz", ".zip", ".pyc",
                   ".pdf", ".bin", ".ico"}
#: Values this short, or without a separator, are words rather than identifiers.
MIN_LENGTH = 8
#: Fields whose values are standard system locations or the operator's own
#: layout rather than anything that names a deployment.
GENERIC_FIELDS = {"schema_version", "description", "tmp_root", "controller_profile",
                  "credential_files", "storage"}
#: Standard container/loopback host-gateway aliases that never identify a private site.
GENERIC_VALUES = frozenset({"host.docker.internal", "host.containers.internal", "host.lima.internal"})


#: A checkout with no profile of its own names one here:
#: ``git config multivac-rsi.siteprofile /path/to/site.json``. Several are allowed,
#: one per --add. It names a path inside another checkout on this host, which is
#: how the per-checkout copies came about; the per-machine profile below is what
#: replaces it.
PROFILE_CONFIG = "multivac-rsi.siteprofile"

# ------------------------------------------------------- where the profile is
#
# Deliberately a copy of the names and the search in ``multivac_rsi.site_profile``,
# because this script has to run with nothing importable: ``install_git_hooks.sh
# --vendor`` copies it beside the hook, inside the git dir and outside every
# branch, where there is no ``src`` on the path and the checked-out branch may
# predate the module. ``tests/test_site_values_stay_local.py`` pins the two
# implementations to the same answers so they cannot drift apart unnoticed.

#: The per-machine directory: the profile, beside the credential files it names.
CONFIG_DIR_NAME = "multivac-rsi"
PROFILE_FILE = "site.json"
#: Written by an operator who has decided this machine holds no site values.
NO_PROFILE_FILE = "no-site-profile"
#: Names profiles explicitly, os.pathsep-separated; set and empty means "none".
PROFILE_ENV = "MULTIVAC_RSI_SITE_PROFILE"
LEGACY_DIR = "examples/sites"
#: The three names these settings had before the package was renamed. Read for
#: one purpose: to refuse, with the new name, instead of going on as if this
#: machine had no profile. The table is multivac_rsi/legacy_identifiers.py; this
#: is its copy for a script that runs with nothing importable, and
#: tests/test_legacy_identifiers.py pins the two together.
OLD_CONFIG_DIR_NAME = "rsiplat"  # legacy-name
OLD_PROFILE_ENV = "RSIPLAT_SITE_PROFILE"  # legacy-name
OLD_PROFILE_CONFIG = "rsiplat.siteprofile"  # legacy-name
FOUND = "found"
DECLARED_NONE = "declared-none"
UNKNOWN = "unknown"


def config_home(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / CONFIG_DIR_NAME


def machine_profile(environ=None) -> Path:
    return config_home(environ) / PROFILE_FILE


class SettingRenamed(ValueError):
    """A setting is still under its old name and nothing is under the new one."""


def renamed_settings(root: Path, environ=None) -> list[str]:
    """One sentence per site setting left under an old name with nothing under the new."""
    environ = os.environ if environ is None else environ
    found = []
    if OLD_PROFILE_ENV in environ and PROFILE_ENV not in environ:
        found.append("the environment variable %s is set and is no longer read: set %s instead"
                     % (OLD_PROFILE_ENV, PROFILE_ENV))
    new_dir = config_home(environ)
    old_dir = new_dir.parent / OLD_CONFIG_DIR_NAME
    if old_dir.exists() and not new_dir.exists():
        found.append("the configuration directory was renamed: move %s to %s (mv %s %s), then check "
                     "that the credential_files its site.json names do not spell the old directory"
                     % (old_dir, new_dir, old_dir, new_dir))
    def is_set(key):
        return subprocess.run(["git", "-C", str(root), "config", "--get-all", key],
                              capture_output=True, text=True).returncode == 0
    if is_set(OLD_PROFILE_CONFIG) and not is_set(PROFILE_CONFIG):
        found.append("git config %s is set and is no longer read: set %s to the same value and "
                     "unset the old key" % (OLD_PROFILE_CONFIG, PROFILE_CONFIG))
    return found


def configured_profiles(root: Path) -> list[Path]:
    done = subprocess.run(["git", "-C", str(root), "config", "--get-all", PROFILE_CONFIG],
                          capture_output=True, text=True)
    if done.returncode:
        return []
    return [Path(line).expanduser() for line in done.stdout.split("\n") if line.strip()]


def legacy_profiles(root: Path) -> list[Path]:
    sites = Path(root) / LEGACY_DIR
    if not sites.is_dir():
        return []
    return [path for path in sorted(sites.glob("*.json")) if path.name not in COMMITTED]


def find_profiles(root: Path, *, environ=None) -> tuple[list[Path], str, list[Path]]:
    """``(profiles, state, searched)`` -- the profiles to compare against.

    ``state`` separates the two reasons there may be none, which the exit status
    turns on:

    * ``DECLARED_NONE`` -- this machine says it has no site values, either
      because the per-machine directory does not exist at all (a clone on a
      machine never set up as a deployment: an outside user running this check,
      and there is genuinely nothing of anyone's to leak) or because it exists
      and holds ``NO_PROFILE_FILE``, which somebody wrote on purpose.
    * ``UNKNOWN`` -- the directory exists, so this machine *was* set up, and the
      profile is not in it and nothing says it should not be. The baseline went
      missing and this check cannot do its job; it refuses.

    The per-machine directory is the discriminator because nothing a checkout
    does can create or remove it. That is the whole move: the baseline used to
    live inside ``examples/sites`` -- inside the thing it guards -- so
    ``git clean -xdf`` took the baseline with it and this check went on
    reporting every tracked file clean, having read nothing.
    """
    environ = os.environ if environ is None else environ
    searched: list[Path] = []
    named = environ.get(PROFILE_ENV)
    if named is not None:
        if not named.strip():
            return [], DECLARED_NONE, searched
        paths = [Path(part).expanduser() for part in named.split(os.pathsep) if part]
        searched += paths
        present = [path for path in paths if path.is_file()]
        # Named and not there is a mistake, not an absence.
        return present, (FOUND if present else UNKNOWN), searched
    renamed = renamed_settings(root, environ)
    if renamed:
        raise SettingRenamed("; ".join(renamed))
    home = config_home(environ)
    one = machine_profile(environ)
    searched.append(one)
    found = [one] if one.is_file() else []
    for path in configured_profiles(root):
        searched.append(path)
        if path.is_file():
            found.append(path)
    for path in legacy_profiles(root):
        searched.append(path)
        found.append(path)
    if found:
        return found, FOUND, searched
    if (home / NO_PROFILE_FILE).exists() or not home.exists():
        return [], DECLARED_NONE, searched
    return [], UNKNOWN, searched


def site_profiles(root: Path) -> list[Path]:
    """The profiles to compare against, without the reason there may be none."""
    return find_profiles(root)[0]


def where_to_put_one(environ=None) -> str:
    return ("put this deployment's profile at %s (cp examples/sites/example.json there and "
            "fill it in), name one with %s=/path/to/site.json, or -- on a machine that has "
            "no site values -- record that: touch %s"
            % (machine_profile(environ), PROFILE_ENV, config_home(environ) / NO_PROFILE_FILE))


def identifying(site: dict) -> set[str]:
    """The strings in a site profile that name this deployment."""
    found: set[str] = set()

    def walk(value):
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    for name, value in site.items():
        if name in GENERIC_FIELDS:
            continue
        walk(value)
    # A path under the home directory is the operator's own layout, not a site name.
    return {value for value in found
            if len(value) >= MIN_LENGTH and not value.startswith("~")
            and value.strip().lower() not in GENERIC_VALUES
            and any(separator in value for separator in "/.:-_")}


def tracked_text_files(root: Path) -> list[Path]:
    listing = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, text=True, check=True)
    files = []
    for name in listing.stdout.split("\0"):
        if not name:
            continue
        path = root / name
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        files.append(path)
    return files


def unreadable_profiles(root: Path) -> list[tuple[Path, str]]:
    """The profiles that exist but cannot be parsed, with why.

    Without this a single unparseable profile left ``values`` empty and the
    check reported no leak -- the same answer a real pass gives.
    """
    broken = []
    for profile in site_profiles(root):
        try:
            json.loads(profile.read_text(encoding="utf-8"))
        except (OSError, ValueError) as reason:
            broken.append((profile, str(reason)))
    return broken


def leaks(root: Path) -> list[str]:
    """``"<path> carries '<value>'"`` for every tracked file that names the site."""
    values: set[str] = set()
    for profile in site_profiles(root):
        try:
            values |= identifying(json.loads(profile.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            # Skipped here and refused in main() via unreadable_profiles, so
            # this never becomes a silent clean verdict.
            continue
    if not values:
        return []
    found = []
    for path in tracked_text_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for value in values:
            if value in text:
                found.append("%s carries %r" % (path.relative_to(root), value))
    return sorted(found)



# --------------------------------------------------------------- by shape
#
# The value scan above can only find what a site profile holds. Two classes it
# structurally cannot find, both of which have leaked:
#
#   * a deployment address that is not a profile value -- the proxy exclusions
#     of the machine a measurement ran on went into a tracked evidence file,
#     and the profile held the proxy's own address but not the ranges it
#     bypasses, so the file was reported clean;
#   * an organization's host name written into prose or a sample command, where
#     the profile holds ``registry.<org>`` but the document says ``<org>``
#     somewhere else in the name.
#
# So this half asks a different question: does this line contain something
# *shaped* like an address or a host name that is not one of the forms reserved
# for documentation? It needs no profile and runs on any checkout.

#: Reserved for documentation and examples, so these are never a leak.
#: RFC 5737 (IPv4 documentation), RFC 3849 is IPv6 and not scanned here.
EXAMPLE_V4 = ("192.0.2.", "198.51.100.", "203.0.113.")
#: The first /24 of each RFC 1918 range is this repository's example
#: convention: 10.0.0.x is what every sample config and test uses. The rest of
#: those ranges is somebody's actual network, which is the thing being guarded.
EXAMPLE_PRIVATE = ("10.0.0.", "172.16.0.", "192.168.0.",
                   # The first /24 of the carrier-grade NAT range, on the same
                   # convention as the three above. It earns a place because
                   # which range an address sits in is sometimes the thing being
                   # tested: tests/test_osworld_model_endpoint_direct.py asserts
                   # that EgressProxy keeps loopback, private and carrier-grade
                   # ranges direct, and an example for that case cannot be
                   # 203.0.113.x without changing what is measured.
                   "100.64.0.")
#: Addresses that name no host: loopback, "any", and broadcast.
NON_HOSTS = ("127.", "0.0.0.0", "255.255.255.255")
#: A range written with its own canonical prefix length names the range itself,
#: not a host in it -- ``src/multivac_rsi/compute/egress.py`` lists exactly these as
#: the networks that never go through a proxy.
CANONICAL_RANGES = {
    "0.0.0.0/0", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
    "100.64.0.0/10", "127.0.0.0/8", "224.0.0.0/4", "240.0.0.0/4", "192.0.2.0/24",
    "198.51.100.0/24", "203.0.113.0/24",
}
#: Individual addresses that are deliberate and are not anybody's deployment.
#: Each one needs its reason here, in this one place, or it does not belong.
ALLOWED_ADDRESSES = {
    # The "which of my addresses would be used to reach the world" idiom in
    # multivac_rsi_evals_harbor: a UDP connect that sends no packet, whose target
    # only decides which route the kernel consults. Changing it changes which
    # interface a multi-homed worker reports, so it stays as it is.
    "10.255.255.255",
    # The address ``example.com`` publishes. ``runs_web.ssh_destination``
    # refuses an address the network will not route, so the test of its
    # positive case needs one that ``ipaddress.is_global`` accepts -- and no
    # range reserved for documentation is global, RFC 5737 included. This is
    # the only example address that is both published as an example and
    # routable, so it is the only one that test can use.
    "93.184.216.34",
}
#: Host-name suffixes that name no organization: reserved for documentation
#: (RFC 2606, RFC 6761) or generic cluster-internal naming.
ALLOWED_SUFFIXES = {
    "example.com", "example.org", "example.net", "example.edu", "example",
    "test", "invalid", "localhost", "local", "internal", "localdomain",
    "cluster.local", "svc", "arpa",
}
#: Public services this repository legitimately names.
ALLOWED_HOSTS = {
    "github.com", "githubusercontent.com", "github.io", "shields.io", "img.shields.io",
    "pypi.org", "files.pythonhosted.org",
    "pythonhosted.org", "python.org", "docker.io", "docker.com", "hub.docker.com",
    "readthedocs.io", "readthedocs.org", "ietf.org", "rfc-editor.org", "w3.org",
    "schema.org", "json.org", "anthropic.com", "claude.ai", "claude.com",
    "openai.com", "huggingface.co", "hf.co", "arxiv.org", "cs.ai", "wikipedia.org",  # cs.ai: arXiv primaryClass={cs.AI} in BibTeX
    "googleapis.com", "google.com", "cloudflare.com", "jsdelivr.net", "unpkg.com",
    "npmjs.com", "cdnjs.cloudflare.com", "nvidia.com", "developer.nvidia.com",
    "pytorch.org", "apache.org", "gnu.org", "kernel.org", "microsoft.com",
    "amazonaws.com", "letsencrypt.org", "mozilla.org", "ubuntu.com", "debian.org",
    "alpinelinux.org", "openssl.org", "sqlite.org", "numpy.org", "scipy.org",
    "jupyter.org", "modal.com", "vast.ai", "wandb.ai", "openreview.net",
    "acm.org", "ieee.org", "gitlab.com", "bitbucket.org", "stackoverflow.com",
    "sourceforge.net", "eleuther.ai", "lmsys.org", "vllm.ai", "deepspeed.ai",
    "ollama.com", "ollama.ai", "promptfoo.dev", "ragas.io", "nixos.org",
    # Package indexes and registries this repository pulls from by name.
    "nodesource.com", "deb.nodesource.com", "nodejs.org", "tsinghua.edu.cn",
    "pypi.tuna.tsinghua.edu.cn", "tuna.tsinghua.edu.cn", "ghcr.io", "nvcr.io",
    "quay.io", "mcr.microsoft.com", "k8s.io", "registry.k8s.io", "kubernetes.io",
    # Upstreams named in task packages and engine configuration.
    "opencode.ai", "models.dev", "miplib.zib.de", "zib.de", "roadef.org",
    "sat-competition.org", "optil.io", "dimacs.rutgers.edu", "rutgers.edu",
}
#: Organization-specific names that are *known* and still here, each with the
#: reason it has not been replaced. This is debt, written where the check can
#: see it, not a policy: an entry here is a thing somebody has to decide.
KNOWN_UNRESOLVED = {
    # A Kubernetes custom-resource name the rjob backend sends with every
    # lease that needs the cluster's FUSE device (``RSI_FUSE_ARG`` in
    # ``plugins/multivac-rsi-runtime-rjob/src/multivac_rsi_runtime_rjob/rjob_rlaunch.py``, and three places that document or
    # test it). It is a functional value, not a mention: this deployment's
    # scheduler only grants the device under this exact name. Replacing it
    # means making it a backend option, which is a flag day for every rjob run
    # config, or giving it a neutral default, which silently stops requesting
    # the device on the cluster that needs it. Neither is this change's call.
    "brainpp.cn",
}
#: Last labels that make a dotted token a host name rather than a file name.
#: Deliberately narrow: ``run.sh`` and ``launch.json`` are not hosts, and a
#: wide list makes this check cry wolf until somebody switches it off.
TLDS = {"com", "org", "net", "edu", "gov", "mil", "int", "cn", "io", "ai", "co",
        "dev", "cloud", "tech", "uk", "jp", "de", "fr", "eu", "ru", "br", "au",
        "ca", "nl", "se", "ch", "it", "es", "kr", "tw", "hk", "sg", "in",
        "example", "test", "invalid", "localhost", "local", "internal", "arpa"}
MULTI_SUFFIX = {"org.cn", "com.cn", "net.cn", "edu.cn", "gov.cn", "ac.cn",
                "co.uk", "org.uk", "ac.uk", "com.au", "co.jp", "cluster.local"}
#: Words that make a line a statement about the network, which is what tells a
#: four-part version number from an address. This repository's prose is full of
#: the former: ``lm-eval 0.4.9.1`` and ``TensorRT 10.13.3.9`` are not hosts.
NETWORK_WORDS = (
    "addr", "host", "proxy", "gateway", "bind", "listen", "connect", "dial",
    "no_proxy", "noproxy", "dns", "nameserver", "resolver", "route", "cidr",
    "subnet", "netmask", "endpoint", "ssh", "scp", "curl", "wget", "ping",
    "tcp", "udp", "socket", "ip=", "ipv4", "interface", "ifconfig", "iptables",
    "ssh_connection", "advertise", "egress", "ingress", "tunnel", "port",
    "netloc", "netns", "network", "unreachable", "enetunreach", "ehostunreach",
    "arrival", "destination", "hostname", "nodename", "bind_host", "listen_host",
)
#: The same words in the other language this repository's documents are written
#: in. Without them a bare address in Chinese prose is not seen at all, which
#: is how one reached a tracked design document and stayed there.
NETWORK_WORDS_CJK = (
    "地址", "网址", "主机", "端点", "端口", "网段",
    "网关", "代理", "出网", "网络", "路由",
    "命名空间", "集群", "内网", "监听", "连接", "网卡",
)
ADDRESS = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(/\d{1,2})?(?![\w.])")
#: A leading dot is allowed before the first label, because that is how a
#: suffix is written in the one place this was found: ``no_proxy`` entries are
#: ``.example.com``, and a lookbehind that refused a preceding dot read the
#: whole deployment's domain suffix as no host at all.
HOSTNAME = re.compile(r"(?<![\w-])((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.){1,8}[a-z][a-z0-9-]{0,23})(?![\w-])",
                      re.IGNORECASE)
#: Lines a scan has to skip: its own rules, and the test that pins them.
SHAPE_EXEMPT_FILES = {"scripts/site_leak_check.py", "tests/test_site_values_stay_local.py"}


def address_is_example(text: str) -> bool:
    """Is this dotted quad one of the forms reserved for documentation?"""
    bare = text.split("/")[0]
    if text in CANONICAL_RANGES or bare in ALLOWED_ADDRESSES:
        return True
    if bare.startswith(EXAMPLE_V4) or bare.startswith(EXAMPLE_PRIVATE):
        return True
    return bare.startswith(NON_HOSTS)


#: Whole words only: ``port`` inside ``support`` and ``report`` made every
#: four-part library version in the documentation look like an address.
NETWORK_WORD = re.compile(r"(?<![a-z0-9_])(?:%s)(?![a-z0-9])"
                          % "|".join(re.escape(word) for word in NETWORK_WORDS), re.IGNORECASE)


def looks_like_a_network_line(line: str) -> bool:
    """Does this line talk about the network, or is it a version number?

    The deliberate limit: a bare dotted quad in prose that says nothing about
    networking is not reported. The alternative was twenty false positives --
    four-part library versions -- and a check nobody runs.
    """
    return bool(NETWORK_WORD.search(line)) or any(word in line for word in NETWORK_WORDS_CJK)


def suffix_of_host(host: str) -> str:
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_SUFFIX:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


def host_is_allowed(host: str) -> bool:
    low = host.lower().strip(".")
    parts = low.split(".")
    if low in KNOWN_UNRESOLVED or suffix_of_host(low) in KNOWN_UNRESOLVED:
        return True
    if parts[-1] not in TLDS:
        # Not a host name at all: a file name, a module path, a version.
        return True
    if low in ALLOWED_HOSTS or suffix_of_host(low) in ALLOWED_HOSTS:
        return True
    suffix = suffix_of_host(low)
    if suffix in ALLOWED_SUFFIXES or parts[-1] in ALLOWED_SUFFIXES:
        return True
    return ".".join(parts[-2:]) in ALLOWED_SUFFIXES


#: Two-character pins, which precede a version and never an address.
VERSION_OPERATOR = ("==", "~=", ">=", "<=", "!=")
PORT_AFTER = re.compile(r":\d{1,5}(?![\d.])")
#: The last word before the quad, looking past the punctuation that separates a
#: label from its value: ``PyTorch: ``, ``host = "``, ``(``.
WORD_BEFORE = re.compile(r"([A-Za-z0-9_+.-]+)[\s:=,'\"(\[{<|]*$")


def written_as_an_address(line: str, match) -> bool:
    """Is this dotted quad written as an address rather than as a version?

    A four-part number is ambiguous on its face. ``TensorRT 10.14.3.9`` and
    ``advertise_host: 10.102.3.4`` have the same shape, and this repository's
    prose carries dozens of the first kind. What tells them apart is what sits
    immediately in front of the number:

    * a prefix (``/8``) or a port (``:443``) makes it an address whatever the
      line says -- in any language. The case this was built for sat in Chinese
      prose as ``<addr>:8060`` and an English word list never saw it;
    * a scheme or a userinfo marker right before it does the same;
    * a version pin (``==``, ``~=``) or the word ``version`` anywhere on the
      line makes it a version;
    * otherwise, if a word sits in front, that word decides: ``host``,
      ``proxy``, ``advertise_host`` and the rest of ``NETWORK_WORDS`` mean an
      address, and any other word -- ``TensorRT``, ``PyTorch``, ``lm-eval`` --
      means a version;
    * and with no word in front (``55000 100.96.1.2`` inside an
      ``SSH_CONNECTION``), the line has to say it is about the network.
    """
    before, after = line[:match.start()], line[match.end():]
    if match.group(5) or PORT_AFTER.match(after):
        return True
    if before.endswith(("://", "@")):
        return True
    if "version" in line.lower():
        return False
    if before.rstrip().endswith(VERSION_OPERATOR):
        return False
    word = WORD_BEFORE.search(before)
    if word and word.group(1)[-1].isalpha():
        return bool(NETWORK_WORD.search(word.group(1)))
    return looks_like_a_network_line(line)


def shapes_in(line: str) -> list[str]:
    """The shape names this line carries that documentation forms do not cover.

    Returns shape names only -- ``"ipv4"``, ``"ipv4-cidr"``, ``"hostname"`` --
    never the text that matched, because this output is read in logs and pasted
    into reports.
    """
    found = []
    for match in ADDRESS.finditer(line):
        octets = [int(part) for part in match.groups()[:4]]
        if any(value > 255 for value in octets):
            continue
        if address_is_example(match.group(0)):
            continue
        if not written_as_an_address(line, match):
            continue
        found.append("ipv4-cidr" if match.group(5) else "ipv4")
    for match in HOSTNAME.finditer(line):
        if not host_is_allowed(match.group(1)):
            found.append("hostname")
    return found


def shape_leaks(root: Path) -> list[str]:
    """``"<path>:<line> carries <shape>"`` for everything the shapes catch."""
    found = []
    for path in tracked_text_files(root):
        name = str(path.relative_to(root))
        if name in SHAPE_EXEMPT_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for shape in sorted(set(shapes_in(line))):
                found.append("%s:%d carries %s" % (name, number, shape))
    return found

def reachable_blobs(root: Path, revisions: list[str]) -> dict[str, set[str]]:
    """blob sha -> the paths it is stored at, for everything ``revisions`` reach.

    A push publishes commits, not a working tree, so this is what a push has to
    be checked against: a tip whose own files are clean still carries whatever
    its history carries.
    """
    listing = subprocess.run(["git", "-C", str(root), "rev-list", "--objects", *revisions],
                             capture_output=True, text=True)
    if listing.returncode:
        return {}
    found: dict[str, set[str]] = {}
    for line in listing.stdout.splitlines():
        sha, _, name = line.partition(" ")
        name = name.strip()
        if not name or Path(name).suffix.lower() in BINARY_SUFFIXES:
            continue
        found.setdefault(sha, set()).add(name)
    return found


#: How many blobs to read from one `git cat-file --batch`. Their contents are
#: held in memory for the length of the batch, and a control host has little.
BATCH = 256


def blobs_carrying(root: Path, shas: list[str], values: set[str]) -> dict[str, list[str]]:
    """blob sha -> the site values its content carries."""
    wanted = [value.encode("utf-8") for value in sorted(values)]
    carried: dict[str, list[str]] = {}
    if not shas or not wanted:
        return carried
    for start in range(0, len(shas), BATCH):
        batch = shas[start:start + BATCH]
        done = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"],
                              input=("\n".join(batch) + "\n").encode(),
                              stdout=subprocess.PIPE)
        stream = done.stdout
        at = 0
        while at < len(stream):
            end = stream.find(b"\n", at)
            if end < 0:
                break
            header = stream[at:end].split()
            at = end + 1
            if len(header) < 3:
                continue
            size = int(header[2])
            body = stream[at:at + size]
            at += size + 1
            if header[1] != b"blob":
                continue
            hits = [value.decode("utf-8") for value in wanted if value in body]
            if hits:
                carried[header[0].decode()] = hits
    return carried


def history_leaks(root: Path, revisions: list[str]) -> list[str]:
    """``"<path> (blob <sha>) carries '<value>'"`` for the commits ``revisions`` reach."""
    values: set[str] = set()
    for profile in site_profiles(root):
        try:
            values |= identifying(json.loads(profile.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    if not values:
        return []
    table = reachable_blobs(root, revisions)
    found = []
    for sha, carried in blobs_carrying(root, list(table), values).items():
        for path in sorted(table[sha]):
            for value in carried:
                found.append("%s (blob %s) carries %r" % (path, sha[:10], value))
    return sorted(found)


def report_shapes(root: Path, quiet: bool) -> int:
    """Print what the shape scan found. 1 when it found anything, else 0.

    Runs with no profile and on any branch, so it is the half that still works
    on a machine that holds no site values at all.
    """
    found = shape_leaks(root)
    if not found:
        if not quiet:
            print("no tracked file in %s is shaped like a deployment address or an"
                  " organization host" % root)
        return 0
    print("%d tracked line(s) are shaped like a deployment address or an organization"
          " host:" % len(found))
    for line in found[:40]:
        print("  " + line)
    if len(found) > 40:
        print("  ... and %d more" % (len(found) - 40))
    print("replace it with a site value -- {site:NAME} -- or with a documentation form:")
    print("  addresses: %s, %s, 127.0.0.1, 0.0.0.0" % (", ".join(EXAMPLE_V4), ", ".join(EXAMPLE_PRIVATE)))
    print("  host names: anything under example.com / .test / .invalid / .local")
    print("if it has to stay, it goes in ALLOWED_ADDRESSES, ALLOWED_HOSTS or")
    print("KNOWN_UNRESOLVED in this script, with the reason written beside it.")
    return 1


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    rest = [item for item in argv if item != "--quiet"]
    history = []
    if "--history" in rest:
        at = rest.index("--history")
        history = rest[at + 1:]
        rest = rest[:at]
    root = Path(rest[0]).resolve() if rest else Path(
        subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                       text=True, check=True).stdout.strip())
    # By shape first, and it decides the exit status together with the value
    # scan below: it is the half that works with no profile, so it must not be
    # skipped by any of the profile-state returns that follow.
    #
    # Not in --history mode. Scanning reachable blobs by shape would report
    # every commit made before this scrub -- which is true, and is a separate
    # decision about history this change does not make.
    shapes = 0 if history else report_shapes(root, quiet)
    try:
        _profiles, state, searched = find_profiles(root)
    except SettingRenamed as error:
        # Refused, not "no site values": the profile is where it always was, under
        # a name this check no longer reads. Passing here would compare nothing.
        print("refused: a site setting is still under its old name, so nothing was compared:")
        for sentence in str(error).split("; "):
            print("  " + sentence)
        return 1
    if state == UNKNOWN:
        # Fail closed. This machine has a multivac-rsi directory, so it was set up as
        # a deployment, and its profile is not there -- so there are values and
        # this check cannot see them. Reporting the tree clean would be an answer
        # reached by reading nothing, which is what it used to do.
        print("refused: no site profile found, so nothing was compared. This machine has %s,"
              % config_home())
        print("so it holds site values; a check that approves what it could not look at is")
        print("worse than no check. Looked for a profile at:")
        for path in searched:
            print("  " + str(path))
        print(where_to_put_one())
        print("A checkout may also name one: git config %s /path/to/site.json" % PROFILE_CONFIG)
        return 1
    if state == DECLARED_NONE:
        if not quiet:
            print("this machine records no site values (%s), so no *value* can leak from"
                  " it; the shape scan above ran anyway" % config_home())
        return shapes
    broken = unreadable_profiles(root)
    if broken:
        print("%d site profile(s) could not be read, so nothing was compared:" % len(broken))
        for profile, reason in broken:
            print("  %s: %s" % (profile, reason))
        print("fix or remove the profile; a checkout that should name another can use"
              " git config %s /path/to/site.json" % PROFILE_CONFIG)
        return 1
    if history:
        found = history_leaks(root, history)
        if found:
            print("%d file(s) in the commits being pushed carry a value from this"
                  " deployment's site profile:" % len(found))
            for line in found[:40]:
                print("  " + line)
            if len(found) > 40:
                print("  ... and %d more" % (len(found) - 40))
            print("the commit a blob came from: git log --find-object=<sha>")
            return 1
        if not quiet:
            print("no commit in %s carries a site value" % " ".join(history))
        return 0
    found = leaks(root)
    if not found:
        if not quiet:
            print("no tracked file in %s carries a site value" % root)
        return shapes
    if shapes:
        print("")
    print("%d tracked file(s) carry a value from this deployment's site profile:" % len(found))
    for line in found[:40]:
        print("  " + line)
    if len(found) > 40:
        print("  ... and %d more" % (len(found) - 40))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
