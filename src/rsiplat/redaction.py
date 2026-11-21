"""What a console may show of a command line or of a tool's arguments.

The consoles show what was actually typed: the command the platform ran on a
lease, the command an Agent ran, the arguments it gave a tool. Shown as
recorded, that text can carry a credential or a proxy address, so it passes
through :func:`shown` first, which removes two things:

* **By value.** Every secret value this process itself holds
  (:func:`rsiplat.failure_text.secret_values`), wherever it occurs.
* **By name.** The value in a slot whose *name* says it is a credential or a
  network proxy: an assignment (``HTTPS_PROXY=...``, ``api_key = "..."``), a
  flag (``--api-key ...``), a quoted field (``"token": "..."``), a header
  (``x-api-key: ...``, ``Authorization: <any scheme> ...``), ``curl -u
  user:password`` and the user-info part of a URL
  (``https://user:secret@host``).

And it hides addresses, as a class of their own (:func:`site_addresses`,
:data:`PRIVATE_NETWORKS`): a deployment's own addresses, read from the site
profile, are shown as the ``{site:NAME}`` the repository writes for them, and
any private, shared or link-local IPv4 address as :data:`ADDRESS` with its
port kept. A public address the site profile does not declare is shown as it
was written: the platform cannot tell a deployment's own public address from
any other one, and an every-IPv4 rule blanks version numbers and test data.
Declaring it in the profile is what hides it.

And it hides a private key's PEM block whole (:data:`_KEY_BLOCK`): everything
from a ``-----BEGIN ... PRIVATE KEY-----`` line to its matching ``END`` line,
or to the end of the text when the text stops before the ``END`` line; and
from the start of the text, or from the END line before it, to an ``END``
line that no BEGIN line opened, when the text starts inside the block. It is
found by its markers and not by how its content looks, so a certificate, a
public key, a digest or a base64 test fixture is left as written.

And it hides a credential whose issuer publishes its shape (:data:`TOKEN_SHAPES`:
GitHub, AWS access key IDs, ``sk-`` keys, Hugging Face, Slack, Google API
keys, GitLab, JSON Web Tokens) wherever it stands, with no name beside it:
a fixed prefix, a length, a character set and an edge on both sides. A secret
of no published shape, standing with no name beside it, is still shown as
written unless this process holds its value.

Both, because neither is enough alone. A console is not the controller and
does not hold the run's own keys, so by value alone it removes nothing of that
run's: measured on the 8074 commands the platform ran across this site, 47
carried proxy settings and value-only redaction touched none of them. And a
name rule alone misses a secret pasted where no name sits beside it.

The name rule reads the name of a slot and not the shape of its value, so
``sort_keys=True``, ``--max-tokens 4096``, ``tokenizer=AutoTokenizer(...)`` and
``KEY_MODE = 'fit'`` stay as written; a value that is itself only a reference
(``$DRIVER_KEY``) stays too, because it says where the secret comes from and
is not one. It is deliberately narrow. What an Agent types is mostly code and
prose about research, where "proxy", "key" and "token" are ordinary words, and
a timeline that blanks them is a timeline nobody can read: the rules below
were each tightened against a false positive found by replaying every recorded
run of this site, and each says which.
"""
from __future__ import annotations

import ipaddress
import re
from collections import Counter
from collections.abc import Iterable, Mapping

from rsiplat import failure_text

#: Words that, as the *last* component of a name, say the slot holds a
#: credential: ``API_KEY``, ``hf_token``, ``clientSecret``, ``x-api-key``.
#: The last component and not any, because a name is read left to right as
#: "whose what": ``KEY_MODE`` is a mode and ``token_count`` is a count, and a
#: substring rule blanked exactly those in an Agent's own code (measured on a
#: recorded Claude Code run: a constant ``KEY_MODE = 'fit'``, twice).
CREDENTIAL_WORDS = frozenset({
    "key", "apikey", "token", "secret", "secrets", "password", "passwords", "passwd", "credential",
    "credentials", "auth", "authorization", "bearer"})
#: The same, for names written as one word: ``PGPASSWORD``, ``DBPASSWORD``,
#: ``AUTHTOKEN``, ``clientsecret``. Only the words long enough that nothing
#: ordinary ends in them -- ``monkey`` and ``hotkey`` end in ``key``. Neither
#: list has ``pwd`` (alone it is the shell's working directory; see
#: :data:`PWD_PLACES`), ``keys`` or ``tokens`` (``sort_keys``, ``max_tokens``):
#: each of those would blank ordinary code to catch a spelling no recorded
#: command of this site has used.
GLUED_WORDS = ("password", "passwd", "token", "secret", "apikey", "credential")
#: What stands before ``key`` or ``token`` when the name is ordinary code and
#: not a credential: ``cache_key``, ``primary_key``, ``sort_key``; ``eos_token``,
#: ``pad_token``. A list of what is known to be harmless and not of what is
#: known to be secret, on purpose: this platform's own keys are
#: ``RSI_DRIVER_KEY`` and ``RSI_BRAINBOX_KEY``, and nobody's list of "kinds of
#: secret key" has ``driver`` or ``brainbox`` in it. Showing a key costs more
#: than hiding a ``cache_key``, so a name nobody has listed is masked, and the
#: list grows by evidence: ``best``, ``stem``, ``water`` and ``plan`` are here
#: because the commands Agents ran on this site used exactly those, and
#: ``eos`` because they set ``eos_token`` eight times.
#:
#: Every entry is a decision to *show* a slot, so it is held to what a
#: redaction rule is held to: each says why it is harmless, a test fails when
#: any one is removed, and a test names words that may never be added
#: (``secret``, ``private``, ``access``, ``api``, ...). Words that look
#: harmless and are not stay out: ``hash_key`` is as often an HMAC key as a
#: table's partition key, and ``new_token`` or ``next_token`` is as often a
#: freshly issued credential as a tokenizer's. Nor does the list need to be
#: complete -- a harmless name it misses is masked, and the run's summary
#: counts masked slots by name, so a name that starts blanking a timeline
#: shows up as one large number.
BENIGN_BEFORE = {
    "key": {
        "cache": "the key a cached entry is stored under",
        "primary": "a database table's identifying column",
        "foreign": "a column that refers to another table's row",
        "composite": "a primary key made of several columns",
        "natural": "a primary key taken from the data itself",
        "surrogate": "a primary key made up for the table",
        "unique": "a column constraint",
        "partition": "the column or field rows are partitioned by",
        "shard": "the field records are sharded by",
        "routing": "the field messages are routed by",
        "sort": "the field results are ordered by",
        "sorting": "the field results are ordered by",
        "order": "the field results are ordered by",
        "group": "the field records are grouped by",
        "grouping": "the field records are grouped by",
        "join": "the column two tables are joined on",
        "merge": "the column two tables are merged on",
        "dedup": "the field duplicates are recognised by",
        "idempotency": "the label that makes a retried request count once; not a secret by design",
        "row": "a row's address in a wide-column store",
        "column": "a column's name",
        "field": "a field's name",
        "index": "an index's name or position",
        "dict": "a key in a dictionary",
        "map": "a key in a map",
        "lookup": "the value a table is looked up by",
        "object": "an object's name in a bucket store, a path and not a credential",
        "bucket": "a bucket's name or the key of an object in it",
        "record": "the field a record is identified by",
        "entry": "the field an entry is identified by",
        "item": "the field an item is identified by",
        "metric": "a metric's name in a results table",
        "best": "the name of the best-scoring entry; an Agent's own code on this site (6 times)",
        "stem": "a layer or file stem used as a key; an Agent's own code on this site (2 times)",
        "water": "a column name in an Agent's own code on this site (once)",
        "plan": "a plan's name; an Agent's own code on this site (once)",
    },
    "token": {
        "eos": "a tokenizer's end-of-sequence token; set by Agents on this site 8 times",
        "bos": "a tokenizer's beginning-of-sequence token",
        "pad": "a tokenizer's padding token",
        "unk": "a tokenizer's unknown-word token",
        "sep": "a tokenizer's separator token",
        "cls": "a tokenizer's classification token",
        "mask": "a tokenizer's mask token",
        "special": "a tokenizer's special tokens",
    },
}
#: ``pwd`` after another word is a password (``MYSQL_PWD``, ``DB_PWD``) unless
#: that word says it is a directory after all (``OLD_PWD``, ``START_PWD``).
#: Alone it is the shell's working directory and names nothing.
PWD_PLACES = frozenset({
    "old", "cur", "current", "orig", "original", "prev", "previous", "start", "initial", "base", "work", "working"})
#: Words that say a name is about a secret wherever they stand in it. With one
#: of these anywhere before the last component, the harmless list does not
#: apply: ``secret_cache_key``, ``private_sort_key``, ``api_index_token``.
SECRET_WORDS = (CREDENTIAL_WORDS - {"key", "token"}) | frozenset({
    "private", "api", "access", "master", "signing", "hmac", "pwd", "passphrase"})
#: A cookie is a credential by another name, wherever the word stands.
COOKIE_WORDS = frozenset({"cookie", "cookies"})
#: What makes a name with ``proxy`` in it a *network* proxy setting:
#: ``NO_PROXY``, ``https_proxy``, ``RSI_DRIVER_PROXY_SCOPE_ID``, ``proxy_url``.
#: Research text says "proxy" for a stand-in metric all the time (``PROXY =
#: "dev-128"``, ``# quick proxy: ...``); across this site's recorded runs every
#: one of the twelve slots a bare-word rule masked in an Agent's commands was
#: that sense. So a name needs one of these beside ``proxy``, and a bare
#: ``proxy`` is masked only when its value is an address.
NETWORK_WORDS = frozenset({
    "http", "https", "all", "no", "ftp", "socks", "socks5", "egress", "driver", "url", "uri", "host",
    "port", "addr", "address", "server", "scope"})
#: Header names read as credentials when written ``Name: value``. A colon
#: after a word is ordinary prose and ordinary code (``if not token:``,
#: ``KEY: see below``), so only names that are headers and nothing else, or
#: that are hyphenated the way headers are (``x-api-key``), are read this way.
HEADER_NAMES = frozenset({"authorization", "proxy-authorization", "cookie", "set-cookie"})

_COMPONENT = re.compile(r"[_\-.\s]+|(?<=[a-z0-9])(?=[A-Z])")
#: A quoted value. It may run over lines (a key file pasted into an assignment
#: does), and its closing quote is optional. Optional, because a caller that
#: shows only the head of a text has the rules read only that head
#: (``limit``): a quoted value whose closing quote lay beyond the cut matched
#: no alternative at all -- the bare-word one cannot start at a quote -- and
#: its first ``limit`` characters went to the screen as typed (measured at
#: 805fffd0: 3991 of a 20000-character value at ``limit=4000``). Every pattern
#: below that takes a value takes its quoted forms from here, so there is one
#: place where a value is allowed to end at the cut.
#:
#: A quote after ``NAME=`` is not always an opening one. ``grep -v 'TOKEN='
#: .env; export API_KEY='...'`` closes a pattern there, and read as an opening
#: quote it pairs with the quote that opens the real key -- so the key itself
#: was left outside every match and shown (the old one-line value pattern did
#: this on one line; letting a value span lines made it reach the next line
#: too). See :func:`shown`'s ``crossing``.
_QUOTED = r""""[^"]*"?|'[^']*'?"""
_QUOTED_VALUE = re.compile(_QUOTED)
#: A slot's name and separator at the very end of a quoted value: ``... API_KEY=``,
#: ``... --token ``, ``... "token": ``. When a value ends this way, its closing
#: quote may just as well be the opening quote of that slot's value.
_OPENS_A_SLOT = re.compile(
    r"""(?:(?<![A-Za-z0-9_$.\-])([A-Za-z_][A-Za-z0-9_]*)[ \t]?=[ \t]?"""
    r"""|(?<![A-Za-z0-9_\-])(--[A-Za-z][A-Za-z0-9_\-]*)(?:=|[ \t]+)"""
    r"""|(["'])([A-Za-z_][A-Za-z0-9_\-]*)\3[ \t]*:[ \t]*)\Z""")
#: ``NAME=value`` / ``name = "value"``: an identifier, ``=``, a quoted string
#: or one shell word.
_ASSIGNMENT = re.compile(
    r"""(?<![A-Za-z0-9_$.\-])([A-Za-z_][A-Za-z0-9_]*)([ \t]?=[ \t]?)(""" + _QUOTED + r"""|[^\s;&|"'`()]+)""")
#: ``a.b.password=value``: a dotted name whose *last* component is exactly one
#: of these words, as ``git config -l``, Java properties and Spring write it.
#: Exactly, not "ends with": ``app.db_password`` and ``exports.createScalarToken``
#: stay as written (the second is the one dotted match a looser form found in
#: this site's 104037 shown text fields, all of it code). No comma in a bare
#: value; and one target of a tuple is left as written (see _tuple_target).
_DOTTED_ASSIGNMENT = re.compile(
    r"""(?<![A-Za-z0-9_$.\-])((?:[A-Za-z_][A-Za-z0-9_\-]*\.)+"""
    r"""(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|credentials?))"""
    r"""([ \t]*=[ \t]*)(""" + _QUOTED + r"""|[^\s;&|"'`(),]+)""", re.I)
#: ``.netrc``: ``password <value>`` after ``login <user>`` on the same line,
#: or at the start of a line -- there only when the value ends its line and
#: the text has a ``machine`` or ``login`` keyword somewhere ("password
#: rotation is due next month" is prose). Lower-case only, as netrc writes it: a word and
#: a space is how prose runs (a looser "credential word, space, value" form
#: matched 839 places in this site's 104037 shown text fields, all of them
#: prose like "key insight" and "token budget"); this one matches none.
_NETRC = re.compile(r"""(?m)((?:(?<![A-Za-z0-9_\-.])login[ \t]+\S+[ \t]+|^[ \t]*)(?:password|passwd))([ \t]+)"""
                    r"""([^\s"'`]+)""")
_TUPLE_ITEM_START = re.compile(r"""[,;(\[{'"`]|^""", re.M)
_IDENTIFIER = re.compile(r"""[A-Za-z_][A-Za-z0-9_]*""")


def _tuple_target(match) -> bool:
    """Whether a dotted ``name = value`` match is one target of a tuple assignment.

    ``self.base_url, self.api_key = base_url, api_key``: the item before the
    name has no ``=`` of its own, a comma follows the value, and the value is
    a bare identifier -- a variable, not a secret. Any one missing and it is a
    list or a lone assignment, masked as usual: ``a.user=me, a.token=<v>, ...``
    (the item before has its own ``=``), ``x, a.token=<v>, y`` (the value is
    not an identifier).
    """
    text, value = match.string, match.group(3)
    before = text[:match.start()].rstrip(" \t")
    if not before.endswith(",") or text[match.end():].lstrip(" \t")[:1] != ",":
        return False
    item = before[:-1]
    starts = [m.end() for m in _TUPLE_ITEM_START.finditer(item)]
    item = item[starts[-1]:] if starts else item
    return "=" not in item and bool(_IDENTIFIER.fullmatch(value))


_NETRC_KEYWORD = re.compile(r"""(?<![A-Za-z0-9_\-.])(?:machine|login)[ \t]""")
#: ``name: value`` as YAML writes it (``kubectl get secret -o yaml``, a
#: config file): the name alone on its line -- indented, or after ``- `` --
#: one identifier with no hyphen (a hyphenated name is the header rule's), the
#: value the rest of the line, a comment allowed after it. Never the bare word
#: ``key``: an unanchored form matched 86 places in this site's 104037 shown
#: text fields, all prose ("the key: ...", "key: insight"); this one matches none.
_YAML_FIELD = re.compile(r"""(?m)^([ \t]*(?:- )?)(?![Kk][Ee][Yy][ \t]*:)([A-Za-z_][A-Za-z0-9_]*)([ \t]*:[ \t]+)"""
                         r"""(""" + _QUOTED + r"""|[^\s"'`#,;{}\[\]]+)(?=[ \t]*(?:\#.*)?$)""")
#: ``--name value`` / ``--name=value``.
_FLAG = re.compile(
    r"""(?<![A-Za-z0-9_\-])(--[A-Za-z][A-Za-z0-9_\-]*)(=|[ \t]+)(""" + _QUOTED + r"""|[^\s;&|"'`\-][^\s;&|"'`]*)""")
#: ``"name": "value"`` / ``'name': 'value'``.
_FIELD = re.compile(r"""(["'])([A-Za-z_][A-Za-z0-9_\-]*)\1([ \t]*:[ \t]*)(""" + _QUOTED + r""")""")
#: The name and colon of ``Name: value``, as a header is written on a command line.
_HEADER_NAME = re.compile(r"""(?<![A-Za-z0-9_\-])([A-Za-z][A-Za-z0-9\-]*):[ \t]*""")
#: The scheme word some headers put before the credential (``Bearer``, ``Token``, ``Digest``).
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9]*[ \t]+")
#: ``curl ... -u user:password`` / ``--user user:password``. Only after
#: ``curl`` in the same command: ``-u`` alone means something else to almost
#: every other program, and ``date -u +%H:%M:%SZ`` -- which an Agent types to
#: stamp nearly every wait loop -- has a colon in its argument too (replaying
#: this site's recorded runs through the unanchored rule masked 40 of them).
_USER_FLAG = re.compile(
    r"""(\bcurl\b[^\n;&|]*?[ \t])(-u|--user)(=|[ \t]+)(""" + _QUOTED + r"""|[^\s;&|"'`]+)""")
#: ``scheme://user:password@host``.
_USERINFO = re.compile(r"""([A-Za-z][A-Za-z0-9+.\-]*://)([^\s/@:"'`]+):([^\s/@"'`]+)(@)""")
#: The same with its ``@`` beyond the cut: a URL whose ``user:...`` runs to the
#: very end of what is read. Looked for only when the text was cut. The ``@``
#: is the one other closing delimiter a pattern here waits for; the header
#: rule already runs to the end of what it is given, and nothing else in this
#: module needs a closing bracket, backquote or heredoc marker to match.
_USERINFO_CUT = re.compile(r"""([A-Za-z][A-Za-z0-9+.\-]*://)([^\s/@:"'`]+):([^\s/@"'`]+)()\Z""")
#: What a text must contain to hold any slot at all: every pattern above needs
#: an ``=``, a ``:`` or a ``--``. Most values have none, and are not read twice.
_MAY_HOLD_A_SLOT = re.compile(r"[=:]|--")
#: What an address looks like: a URL, or ``host:port``.
_ADDRESS = re.compile(r"://|^[A-Za-z0-9.\-]+:\d{2,5}$")

#: How a masked slot is tallied, by what its name says it holds.
PROXY, CREDENTIAL, SESSION = "proxy", "credential", "session"
#: How a hidden address is tallied: ``(ADDRESS_CLASS, "site:NAME")``,
#: ``(ADDRESS_CLASS, "site:NAME:host")`` or ``(ADDRESS_CLASS, PRIVATE)``. A
#: class of its own and never one of the by-name classes above, so "an address
#: was hidden" is not read as "a credential was hidden".
ADDRESS_CLASS, PRIVATE = "address", "private"
#: How a hidden private-key block is tallied: ``(KEY_BLOCK_CLASS, "RSA PRIVATE KEY")``,
#: the label of its BEGIN line. A class of its own, like an address.
KEY_BLOCK_CLASS = "key_block"
#: A PEM private-key block, found by its markers: a BEGIN line whose label
#: ends in ``PRIVATE KEY`` (RSA, EC, DSA, OPENSSH, ENCRYPTED, plain PKCS#8;
#: ``PGP PRIVATE KEY BLOCK`` too), up to the END line with the same label --
#: or up to the end of the text, so a text cut before the END line shows none
#: of the key. Nothing is enumerated and nothing is judged by entropy:
#: ``BEGIN CERTIFICATE`` and ``BEGIN PUBLIC KEY`` do not match.
_KEY_BLOCK = re.compile(r"-----BEGIN ((?:[A-Z0-9]+ ){0,4}PRIVATE KEY(?: BLOCK)?)-----(.*?)(-----END \1-----|\Z)", re.S)
#: An END line of a private key. One that no BEGIN line opened -- the text
#: starts inside a block, as ``tail -n`` and every tool that keeps only an
#: output's end leave it -- hides everything before it back to the start of
#: the text or to the previous END line: the mirror of a BEGIN line with no END.
_KEY_END = re.compile(r"-----END ((?:[A-Z0-9]+ ){0,4}PRIVATE KEY(?: BLOCK)?)-----")
#: How a value hidden by its issuer's published shape is tallied:
#: ``(TOKEN_SHAPE_CLASS, kind)``, ``kind`` a name from :data:`TOKEN_SHAPES`.
#: A class of its own, like a key block.
TOKEN_SHAPE_CLASS = "token_shape"
#: Credentials whose issuer publishes their shape -- a fixed prefix, a length
#: and a character set -- found wherever they stand, with no name beside them:
#: the prefix is the issuer's mark and not a word. Each row is ``(kind,
#: prefix, rest)`` and names where the shape is documented. Every match needs
#: an edge on both sides (no letter, digit, ``_`` or ``-`` touching it), so
#: ``task-specific``, ``risk-averse``, ``hf_hub_download`` and ``XAKIA...``
#: are left as written. Measured before this rule existed: on the 128276 text
#: fields this site's timelines show, none of these shapes occurs, so the
#: rule's worth here rests on its shapes and its synthetic cases, not on what
#: it found. The whole value is replaced, prefix included, so the by-name rule
#: reads it as already masked and a value is counted once.
TOKEN_SHAPES = (
    # GitHub, "Behind GitHub's new authentication token formats" (2021): a
    # ghp_/gho_/ghu_/ghs_/ghr_ prefix and 36 base62 characters; fine-grained
    # personal access tokens are github_pat_ and 82 more (50-255 here errs
    # toward hiding more).
    ("github", r"gh[pousr]_", r"[A-Za-z0-9]{36}"),
    ("github", r"github_pat_", r"[A-Za-z0-9_]{50,255}"),
    # AWS IAM user guide, "Understanding unique ID prefixes": an access key ID
    # is AKIA (long-term) or ASIA (temporary) and 16 upper-case letters or digits.
    ("aws", r"AKIA|ASIA", r"[A-Z0-9]{16}"),
    # OpenAI and Anthropic secret keys: sk- (sk-proj-, sk-ant-api03-, ...) and
    # at least 20 more characters with a digit among them. The digit and the
    # length keep a hyphenated word (``sk-learn``) out.
    ("sk", r"sk-", r"(?=[A-Za-z0-9_\-]*[0-9])[A-Za-z0-9_\-]{20,}"),
    # Hugging Face, "User access tokens": hf_ and a run of letters (34 in
    # practice); both cases required, so a long lower-case name is not one.
    ("huggingface", r"hf_", r"(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[a-z])[A-Za-z0-9]{30,}"),
    # Slack API, "Token types": xoxb-, xoxp-, xoxa-, xoxo-, xoxr-, xoxs- and
    # dash-separated groups, at least 20 characters after the prefix.
    ("slack", r"xox[abposr]-", r"(?=[A-Za-z0-9\-]{20})[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+"),
    # Google Cloud, "API keys": AIza and 35 characters.
    ("google", r"AIza", r"[0-9A-Za-z_\-]{35}"),
    # GitLab, "Personal access tokens" (token prefixes): glpat- and 20 characters.
    ("gitlab", r"glpat-", r"[0-9A-Za-z_\-]{20,}"),
    # A JSON Web Token, RFC 7519: header, payload and signature in base64url,
    # dot-separated; header and payload are JSON objects, so each starts eyJ.
    # One base64 JSON blob alone (``eyJhIjoxfQ==``) is not one.
    ("jwt", r"eyJ", r"[A-Za-z0-9_\-]{5,}\.eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{10,}"),
)
_TOKEN_SHAPE = re.compile(r"(?<![A-Za-z0-9_\-])(?:%s)(?![A-Za-z0-9_\-])" % "|".join(
    "(?P<t%d>(?:%s)%s)" % (index, prefix, rest) for index, (_kind, prefix, rest) in enumerate(TOKEN_SHAPES)))
#: Text without one of these cannot hold a shape: checked before the pattern runs.
_TOKEN_NEEDLES = ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "AKIA", "ASIA", "sk-", "hf_", "xox",
                  "AIza", "glpat-", "eyJ")
#: What a private, shared or link-local IPv4 address is shown as. A port after
#: it stays: ``[ADDRESS]:22`` still says ssh, and that is most of what an
#: error about it needs to say.
ADDRESS = "[ADDRESS]"
#: The ranges :data:`ADDRESS` replaces: RFC 1918, the shared (CGNAT) range
#: RFC 6598 and link-local. ``ipaddress``'s own ``is_private`` is not used:
#: whether it counts 100.64/10 differs between Python releases.
PRIVATE_NETWORKS = tuple(ipaddress.ip_network(network) for network in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16"))
#: A dotted quad standing alone. A digit or a dot before it, or a digit, or a
#: dot and a digit after it, make it part of something longer -- a version
#: (``1.10.0.0.1``, ``10.0.0.1.2``) -- which is left alone whole.
_DOTTED_QUAD = re.compile(r"(?<![0-9.])\d{1,3}(?:\.\d{1,3}){3}(?![0-9]|\.[0-9])")
#: What any address has somewhere: a digit, a dot, a digit. Most text has none.
_A_DOTTED_DIGIT = re.compile(r"\d\.\d")
#: A reference to a site value, as :func:`shown` writes one and as a
#: configuration names one: a slot holding only that is not a secret any more
#: than ``$DRIVER_KEY`` is.
_SITE_REFERENCE = re.compile(r"\{site:[a-z][a-z0-9_]*(?::host)?\}(?::\d{1,5})?/?")
#: The host of ``scheme://[user@]host[:port]...`` and of ``user@host``.
_URL_HOST = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://(?:[^@/\s]*@)?([^:/?#\s\[\]{}]+)")
_HOST_PORT = re.compile(r"(?:[^@\s/]+@)?([A-Za-z0-9.\-]+)(?::\d{1,5})?")
_IMAGE_HOST = re.compile(r"([A-Za-z0-9.\-]+)(?::\d{1,5})?/[^\s]+")
#: A domain name: two labels or more, the last one alphabetic.
_DOMAIN = re.compile(r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}")
#: The shortest host a site value is replaced by: seven, the length of the shortest dotted quad.
MIN_HOST_LENGTH = 7
#: Words in a site field's name that say its value is an address even when it
#: is written as a bare host (``control_host``, ``values.gateway_ip``).
SITE_NETWORK_WORDS = NETWORK_WORDS | frozenset({
    "domain", "endpoint", "ip", "registry", "gateway", "hostname", "dns", "base", "ssh", "proxy"})
#: How far past a limit the name rules still read, so that a value which
#: starts just inside the limit is seen whole enough to be recognised (and
#: masked) rather than shown as its first few characters.
LOOKAHEAD = 256
#: How deep a value inside a value inside a value is still read
#: (``RUN="sh -c 'API_KEY=... ./go'"``). Past it the text is left as it is.
NESTING = 6


def _quoted(value: str) -> tuple[str, str, str]:
    """``(opening quote, what is inside, closing quote)`` of a matched value; a bare word has neither quote."""
    if value[:1] in ('"', "'"):
        if len(value) >= 2 and value[-1] == value[0]:
            return value[0], value[1:-1], value[0]
        return value[0], value[1:], ""
    return "", value, ""


def _unquoted(value: str) -> str:
    return _quoted(value)[1]


def _parts(name: str) -> list[str]:
    return [part.lower() for part in _COMPONENT.split(name.lstrip("-")) if part]


def name_class(name: str) -> str | None:
    """What ``name`` says its slot holds: a proxy, a credential, a session, or None.

    The name is split into components (``_``, ``-``, ``.`` and camelCase) and
    read by :data:`COOKIE_WORDS`, then by its last component
    (:data:`CREDENTIAL_WORDS`, :data:`GLUED_WORDS`), then by ``proxy`` (see
    :data:`NETWORK_WORDS`; a bare ``proxy`` answers proxy here and
    :func:`masks` then asks its value to be an address). In that order: a name
    that says both, ``Proxy-Authorization`` or ``proxy_password``, is the
    credential of an authenticated proxy, and reading ``proxy`` first let
    every one of them through. A bare lower-case ``key`` -- the commonest
    keyword argument there is -- names nothing, and neither does a ``key`` or
    ``token`` that the word before it says is ordinary (:data:`BENIGN_BEFORE`).
    """
    parts = _parts(name)
    if not parts or name.lstrip("-") == "key":
        return None
    if COOKIE_WORDS.intersection(parts):
        return SESSION
    last, before = parts[-1], parts[-2] if len(parts) > 1 else ""
    # A harmless word excuses a ``key`` or ``token`` only in a name that says
    # nothing secret elsewhere: ``secret_cache_key`` was masked at 805fffd0 and
    # shown once ``cache`` was listed, the one name in that change that went
    # from hidden to shown.
    said_secret = any(part in SECRET_WORDS or part.endswith(GLUED_WORDS) for part in parts[:-1])
    if before in BENIGN_BEFORE.get(last, ()) and not said_secret:
        return None
    if last in CREDENTIAL_WORDS or last.endswith(GLUED_WORDS):
        return CREDENTIAL
    # ``pwd`` after a place word is a directory only when that is the whole
    # name (``OLD_PWD``); ``DB_OLD_PWD`` is a database's previous password.
    if last.endswith("pwd") and len(parts) > 1 and not (len(parts) == 2 and before in PWD_PLACES):
        return CREDENTIAL
    if "proxy" in parts or "proxies" in parts:
        if len(parts) == 1 or NETWORK_WORDS.intersection(parts):
            return PROXY
    return None


def masks(name: str, value: str) -> str | None:
    """The class ``name`` gives its slot when ``value`` is one to mask there, else None.

    A value is masked when the name asks for it, it is long enough to be a
    secret, and it is not merely a reference (``$DRIVER_KEY``,
    ``{site:egress_proxy}``) or already masked. The one test of a value's content is for a bare ``proxy``:
    research text uses the word for a stand-in, so there the value must also
    be an address.
    """
    kind = name_class(name)
    inner = _unquoted(value)
    if (kind is None or len(inner) < failure_text.MIN_SECRET_LENGTH or inner.startswith("$")
            or inner.startswith(failure_text.REDACTED) or _SITE_REFERENCE.fullmatch(inner)):
        return None
    if kind == PROXY and len(_parts(name)) == 1 and not _ADDRESS.search(inner):
        return None
    return kind


class SiteAddresses:
    """A site profile's addresses, ready to be found in text and replaced by name.

    ``state`` says where they came from -- ``"loaded"``, or why there are none
    (:func:`machine_site_addresses`) -- so a reader that found no profile says
    so instead of quietly hiding less.
    """

    def __init__(self, replacements: Mapping[str, str], state: str = "loaded") -> None:
        #: text -> what it is shown as (``{site:NAME}`` / ``{site:NAME:host}``).
        self.replacements = dict(replacements)
        self.state = state
        texts = sorted(self.replacements, key=len, reverse=True)
        # Whole words only: a site host inside a longer name is a different name.
        self.pattern = (re.compile(r"(?<![A-Za-z0-9.\-])(?:%s)(?![A-Za-z0-9\-]|\.[A-Za-z0-9])"
                                   % "|".join(re.escape(text) for text in texts)) if texts else None)

    def __bool__(self) -> bool:
        return self.pattern is not None

    def replace(self, text: str, tally: Counter | None = None) -> str:
        # Plain substring tests first: nearly every text holds none of them,
        # and the pattern's look-arounds cost a step at every character.
        if self.pattern is None or not text or not any(item in text for item in self.replacements):
            return text

        def swap(match):
            shown_as = self.replacements[match.group(0)]
            if tally is not None:
                tally[(ADDRESS_CLASS, shown_as[1:-1])] += 1
            return shown_as

        return self.pattern.sub(swap, text)


def _an_ipv4(text: str) -> bool:
    try:
        ipaddress.IPv4Address(text)
    except ValueError:
        return False
    return True


def _a_host(text: str) -> bool:
    """Is ``text`` a host a deployment could be reached by: an IPv4 address or a domain name?"""
    if len(text) < MIN_HOST_LENGTH:
        return False
    if _an_ipv4(text):
        # Loopback and "any" name no deployment: every machine has them.
        address = ipaddress.IPv4Address(text)
        return not (address.is_loopback or address.is_unspecified)
    # ``localhost`` has no dot, so is no domain.
    return bool(_DOMAIN.fullmatch(text))


def site_addresses(site: Mapping | None, state: str = "loaded") -> SiteAddresses:
    """The addresses a site profile names, each to be shown as the name it has there.

    Every string in the profile is looked at -- ``values`` under their own
    names, the profile's top-level fields under theirs -- and of each, what is
    an address: a whole value that is a URL or ``[user@]host[:port]`` is shown
    as ``{site:NAME}``, and the host inside it, or the registry host of an
    image reference, as ``{site:NAME:host}`` (an address is also written
    without the scheme and port it was configured with). A comma- or
    space-separated list is read item by item. Paths, names and numbers are
    not addresses and are left to the leak check that keeps them out of the
    repository.
    """
    found: dict[str, str] = {}
    if not site:
        return SiteAddresses(found, state)

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, Mapping):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from strings(item)

    named: list[tuple[str, object]] = sorted((name, value) for name, value in (site.get("values") or {}).items())
    named += sorted((name, value) for name, value in site.items() if name != "values")
    wholes: list[tuple[str, str]] = []
    hosts: list[tuple[str, str]] = []
    for name, value in named:
        says_network = bool(set(_parts(name)) & SITE_NETWORK_WORDS)
        for text in strings(value):
            for item in dict.fromkeys([text, *(part for part in re.split(r"[,\s]+", text) if part)]):
                url, bare, image = _URL_HOST.match(item), _HOST_PORT.fullmatch(item), _IMAGE_HOST.fullmatch(item)
                if url:
                    host, whole = url.group(1), item
                elif bare and (item != bare.group(1) or says_network or _an_ipv4(item)):
                    # ``user@host`` and ``host:port`` are addresses by their shape; a
                    # bare ``name.ext`` is one only where the field says so --
                    # ``credentials.env`` is a file.
                    host, whole = bare.group(1), item
                elif image and ("." in image.group(1) or ":" in item.split("/")[0]):
                    host, whole = image.group(1), None
                else:
                    continue
                if not _a_host(host):
                    continue
                if whole is not None:
                    wholes.append((whole, "{site:%s}" % name))
                hosts.append((host, "{site:%s:host}" % name))
    # A whole value wins over the same text found as the host of another one:
    # it is shown under the name it was configured by.
    for text, shown_as in wholes + hosts:
        found.setdefault(text, shown_as)
    return SiteAddresses(found, state)


def machine_site_addresses() -> SiteAddresses:
    """This machine's site profile's addresses, or none and the reason.

    Read through :func:`rsiplat.site_profile.find_profiles`, so its three
    answers stay distinct: ``"loaded"``; ``"none on this machine"`` when the
    machine says it holds no site values; ``"profile missing"`` when it was set
    up as a deployment and the profile is gone -- the one where a console hides
    fewer addresses than it should, so it is said rather than assumed away.
    """
    try:
        from rsiplat import site_profile
    except ImportError:
        return SiteAddresses({}, "site profiles cannot be read here")
    try:
        paths, state, _searched = site_profile.find_profiles()
    except Exception as error:  # noqa: BLE001 - a console must still show what it can
        return SiteAddresses({}, "unreadable (%s)" % type(error).__name__)
    if state == site_profile.DECLARED_NONE:
        return SiteAddresses({}, "none on this machine")
    if not paths:
        return SiteAddresses({}, "profile missing")
    try:
        key = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    except OSError:
        key = None
    # A console redacts row by row; the profile is read again only when it changed.
    if key is not None and _MACHINE_SITE.get("key") == key:
        return _MACHINE_SITE["answer"]
    answer = _load_site_addresses(site_profile, paths)
    if key is not None:
        _MACHINE_SITE.update(key=key, answer=answer)
    return answer


_MACHINE_SITE: dict = {}


def _load_site_addresses(site_profile, paths) -> SiteAddresses:
    replacements: dict[str, str] = {}
    for path in paths:
        try:
            site = site_profile.load_site(path)
        except Exception as error:  # noqa: BLE001
            return SiteAddresses(replacements, "unreadable (%s)" % type(error).__name__)
        for text, shown_as in site_addresses(site).replacements.items():
            replacements.setdefault(text, shown_as)
    return SiteAddresses(replacements)


def key_blocks(text: str, tally: Counter | None = None) -> str:
    """``text`` with the content of every PEM private-key block (:data:`_KEY_BLOCK`) removed.

    The BEGIN line stays, so a reader sees that a key was there and of which
    kind; so does the END line when the text has one. An END line that no
    BEGIN line opened (a text that keeps only the end of a key) hides what
    precedes it back to the start of the text or to the END line before it,
    and stays too.
    """
    if not text or "PRIVATE KEY" not in text:
        return text

    def swap(match):
        if tally is not None:
            tally[(KEY_BLOCK_CLASS, match.group(1))] += 1
        return "-----BEGIN %s-----%s%s" % (match.group(1), failure_text.REDACTED, match.group(3))

    text = _KEY_BLOCK.sub(swap, text)
    # Then the END lines no BEGIN line opened: everything before each, back to
    # the start of the text or to the END line before it, is the rest of a key.
    pieces, last = [], 0
    for match in _KEY_END.finditer(text):
        closed = "-----BEGIN %s-----%s" % (match.group(1), failure_text.REDACTED)
        before = text[last:match.start()]
        if not before.endswith(closed) and before != failure_text.REDACTED:
            if tally is not None:
                tally[(KEY_BLOCK_CLASS, match.group(1))] += 1
            before = failure_text.REDACTED
        pieces.append(before + match.group(0))
        last = match.end()
    return "".join(pieces) + text[last:]


def token_shapes(text: str, tally: Counter | None = None) -> str:
    """``text`` with every credential of a published shape (:data:`TOKEN_SHAPES`) replaced whole."""
    if not text or not any(needle in text for needle in _TOKEN_NEEDLES):
        return text

    def swap(match):
        if tally is not None:
            tally[(TOKEN_SHAPE_CLASS, TOKEN_SHAPES[int(match.lastgroup[1:])][0])] += 1
        return failure_text.REDACTED

    return _TOKEN_SHAPE.sub(swap, text)


def private_addresses(text: str, tally: Counter | None = None) -> str:
    """``text`` with every private, shared or link-local IPv4 address shown as :data:`ADDRESS`."""
    if not text or "." not in text or not _A_DOTTED_DIGIT.search(text):
        return text

    def swap(match):
        try:
            address = ipaddress.IPv4Address(match.group(0))
        except ValueError:
            return match.group(0)
        if not any(address in network for network in PRIVATE_NETWORKS):
            return match.group(0)
        if tally is not None:
            tally[(ADDRESS_CLASS, PRIVATE)] += 1
        return ADDRESS

    return _DOTTED_QUAD.sub(swap, text)


def shown(text, *, secrets: Iterable[str] | None = None, tally: Counter | None = None,
          limit: int | None = None, site: SiteAddresses | None = None) -> str:
    """``text`` with every secret this process holds and every named credential removed.

    ``secrets`` are the values to remove by value; left out, they are read from
    this process's environment, which is right for one call and wasteful for a
    thousand -- a caller redacting a whole run reads them once and passes them.
    ``tally``, when given, counts what was masked: ``("value",)`` for each
    by-value replacement and ``(class, NAME)`` for each by-name one, the class
    being :func:`name_class`'s. It counts and never keeps a value.

    ``limit`` is for a caller that will show only the first ``limit``
    characters: the answer is then at most that long, and the name rules are
    run on that much of the text and not on all of it. A command the platform
    ran can be megabytes (a whole file passed on the command line; one
    recorded ledger of this site holds 35 MB in 979 entries), and five
    patterns over all of it took ten seconds to show four thousand
    characters. What a limit does and does not promise: a secret this process
    holds is removed by value from the whole text before any cut, so the cut
    cannot leave half of one behind; a value masked by name is masked from
    where it starts whether or not its end -- its closing quote, the ``@``
    after a URL's password -- lies within what is read, because every pattern
    accepts a value that ends at the cut (:data:`_QUOTED`,
    :data:`_USERINFO_CUT`). A slot whose *name* lies beyond what is read is not
    looked at, and nothing beyond the limit is shown.

    ``site`` is a site profile's addresses (:func:`site_addresses`,
    :func:`machine_site_addresses`), replaced by value with the name each has
    there; left out, only the private-range rule hides addresses. Addresses
    are tallied as ``(ADDRESS_CLASS, ...)``, apart from the by-name classes.
    A private key's PEM block is removed whole (:func:`key_blocks`), before
    any cut, and tallied as ``(KEY_BLOCK_CLASS, label)``; so is a credential
    of a published shape (:func:`token_shapes`), tallied as
    ``(TOKEN_SHAPE_CLASS, kind)``.
    """
    text = str(text or "")
    if not text:
        return text
    held = failure_text.secret_values() if secrets is None else secrets
    if tally is None:
        out = failure_text.redact(text, held)
    else:
        out = text
        for secret in sorted({item for item in held if isinstance(item, str)
                              and len(item) >= failure_text.MIN_SECRET_LENGTH}, key=len, reverse=True):
            found = out.count(secret)
            if found:
                tally[("value",)] += found
                out = out.replace(secret, failure_text.REDACTED)
    # A key block by its markers, on the whole text and before any cut: the
    # END line may lie far beyond what is shown.
    out = key_blocks(out, tally)
    # A credential of a published shape, likewise on the whole text: a cut
    # could leave a prefix and half a token, which no shape matches.
    out = token_shapes(out, tally)
    if site:
        # By value, like a secret, so before any cut: a cut cannot leave half
        # of a site's address behind.
        out = site.replace(out, tally)

    cut = limit is not None and len(out) > max(0, limit) + LOOKAHEAD
    if limit is not None:
        out = out[:max(0, limit) + LOOKAHEAD]

    def note(kind, name):
        if tally is not None:
            tally[(kind, name.lstrip("-").upper())] += 1

    def by_name(text, depth=0):
        if depth > NESTING or not text:
            return text

        def inside(value):
            """A value that is not itself masked, read again for the slots inside it.

            ``--build-arg HF_TOKEN=...`` and ``RUN="API_KEY=... ./go"`` each
            hold a credential inside the value of a slot whose own name says
            nothing. The outer match used to return its value as typed, and
            the inner slot was never looked at because the outer had consumed it.
            """
            opening, inner, closing = _quoted(value)
            if not _MAY_HOLD_A_SLOT.search(inner):
                return value
            return opening + by_name(inner, depth + 1) + closing

        def crossing(match, value):
            """Where to resume when ``value``'s closing quote may open another slot's value, else None.

            ``grep -v 'TOKEN=' .env; export API_KEY='...'``: read left to right,
            ``TOKEN=`` takes ``' .env; export API_KEY='`` as its value, and the
            key after it lies outside every match. Which quote opens and which
            closes cannot be told from the text, so both readings are taken and
            whatever either masks is masked: if a quoted value ends with a
            slot's name (:data:`_OPENS_A_SLOT`) and the value that would
            follow its closing quote is one that name masks, that value is
            masked too, and reading resumes after it.
            """
            _opening, inner, closing = _quoted(value)
            if not closing:
                return None
            end = _OPENS_A_SLOT.search(inner)
            if end is None:
                return None
            name = end.group(1) or end.group(2) or end.group(4)
            if name.startswith("--no-"):
                return None
            after = _QUOTED_VALUE.match(match.string, match.end() - 1)
            kind = masks(name, after.group(0))
            if kind is None:
                return None
            note(kind, name)
            return after.end()

        def joined(shown_value, over):
            """A value as shown, followed by the masked value its closing quote opened, if any."""
            return shown_value if over is None else shown_value[:-1] + failure_text.REDACTED

        def assignment(match):
            name, equals, value = match.group(1), match.group(2), match.group(3)
            # ``token=make_token(user)`` is a call, not a credential: the value
            # pattern stops at the parenthesis, which is how it is told apart.
            called = match.string[match.end():match.end() + 1] == "("
            # A trailing comma separates arguments and is not part of the value.
            tail = "," if value.endswith(",") and value[0] not in "\"'" else ""
            kind = None if called else masks(name, value[:len(value) - len(tail)])
            over = None if called else crossing(match, value)
            if kind is None:
                return name + equals + joined(inside(value), over), over or match.end()
            note(kind, name)
            return name + equals + failure_text.REDACTED + tail, over or match.end()

        def dotted(match):
            name, equals, value = match.group(1), match.group(2), match.group(3)
            last = name.rsplit(".", 1)[-1]
            # ``self.token=make_token(u)`` is a call, as for a plain assignment.
            called = match.string[match.end():match.end() + 1] == "("
            kind = None if called or _tuple_target(match) else masks(last, value)
            if kind is None:
                return match.group(0), match.end()
            note(kind, name)
            return name + equals + failure_text.REDACTED, match.end()

        def netrc(match):
            lead, gap, value = match.group(1), match.group(2), match.group(3)
            if not lead.lstrip(" \t").startswith("login") and not (
                    re.match(r"[ \t]*(?:\n|$)", match.string[match.end():])
                    and _NETRC_KEYWORD.search(match.string)):
                return match.group(0), match.end()
            kind = masks("password", value)
            if kind is None:
                return match.group(0), match.end()
            note(kind, "NETRC_PASSWORD")
            return lead + gap + failure_text.REDACTED, match.end()

        def yaml_field(match):
            indent, name, colon, value = match.group(1), match.group(2), match.group(3), match.group(4)
            kind = masks(name, value)
            if kind is None:
                return match.group(0), match.end()
            note(kind, name)
            opening, _inner, closing = _quoted(value)
            return indent + name + colon + opening + failure_text.REDACTED + closing, match.end()

        def flag(match):
            name, gap, value = match.group(1), match.group(2), match.group(3)
            # ``--no-auth`` switches something off; the word after it is not its value.
            kind = None if name.startswith("--no-") else masks(name, value)
            over = crossing(match, value)
            if kind is None:
                return name + gap + joined(inside(value), over), over or match.end()
            note(kind, name)
            return name + gap + failure_text.REDACTED, over or match.end()

        def field(match):
            quote, name, colon, value = match.group(1), match.group(2), match.group(3), match.group(4)
            kind = masks(name, value)
            over = crossing(match, value)
            if kind is None:
                return quote + name + quote + colon + joined(inside(value), over), over or match.end()
            note(kind, name)
            opening, _inner, closing = _quoted(value)
            return quote + name + quote + colon + joined(opening + failure_text.REDACTED + closing, over), \
                over or match.end()

        def scan(pattern, handler, text):
            """``pattern.sub(handler, text)``, except that a handler may say where reading resumes."""
            kept, at = [], 0
            while True:
                match = pattern.search(text, at)
                if match is None:
                    break
                piece, resume = handler(match)
                kept.append(text[at:match.start()])
                kept.append(piece)
                at = resume
            kept.append(text[at:])
            return "".join(kept)

        def headers(text):
            """Mask a credential header's whole value: to its closing quote, else to the end of the line.

            The whole value and not one word of it. ``Authorization: Digest
            username="u", response="..."`` carries its credential four words
            in, and a rule that masked the first word after ``Bearer`` or
            ``Basic`` left ``Token <key>`` untouched and turned ``ApiKey
            <key>`` into ``[REDACTED] <key>`` -- worse than nothing, since the
            line then looks handled. Whether to mask is decided by the first
            word after an optional scheme word: long enough to be a secret and
            not a reference. A value whose closing quote is not in what is
            read runs to the end of its line, or of the text.
            """
            kept, done = [], 0
            for match in _HEADER_NAME.finditer(text):
                name = match.group(1)
                if match.start() < done or (name.lower() not in HEADER_NAMES and "-" not in name):
                    continue
                kind = name_class(name)
                if kind is None:
                    continue
                start = match.end()
                end = text.find("\n", start)
                end = len(text) if end < 0 else end
                opener = text[match.start() - 1] if match.start() and text[match.start() - 1] in "\"'`" else ""
                if opener:
                    at = start
                    while True:
                        at = text.find(opener, at, end)
                        if at < 0 or text[at - 1] != "\\":
                            break
                        at += 1
                    end = at if at >= 0 else end
                rest = text[start:end]
                scheme = _SCHEME.match(rest)
                value_at = scheme.end() if scheme else 0
                words = rest[value_at:].split(None, 1)
                # Without its quotes, as masks() reads a value: a quoted "[REDACTED]"
                # is already masked, and two quote marks do not make "abcd" long enough.
                first = _unquoted(words[0]) if words else ""
                if (len(first) < failure_text.MIN_SECRET_LENGTH or first.startswith("$")
                        or first.startswith(failure_text.REDACTED)):
                    continue
                kept.append(text[done:start + value_at] + failure_text.REDACTED)
                done = end
                note(kind, name)
            kept.append(text[done:])
            return "".join(kept)

        def user_flag(match):
            before, name, gap, value = match.group(1), match.group(2), match.group(3), match.group(4)
            opening, inner, closing = _quoted(value)
            user, colon, password = inner.partition(":")
            if (not colon or len(password) < failure_text.MIN_SECRET_LENGTH or password.startswith("$")
                    or password.startswith(failure_text.REDACTED)):
                return match.group(0)
            note(CREDENTIAL, "USER")
            return before + name + gap + opening + user + ":" + failure_text.REDACTED + closing

        def userinfo(match):
            password = match.group(3)
            if password.startswith("$") or password.startswith(failure_text.REDACTED):
                return match.group(0)
            note(CREDENTIAL, "URL_USERINFO")
            return match.group(1) + match.group(2) + ":" + failure_text.REDACTED + match.group(4)

        text = scan(_ASSIGNMENT, assignment, text)
        text = scan(_DOTTED_ASSIGNMENT, dotted, text)
        text = scan(_NETRC, netrc, text)
        text = scan(_FLAG, flag, text)
        text = scan(_FIELD, field, text)
        text = scan(_YAML_FIELD, yaml_field, text)
        text = headers(text)
        text = _USER_FLAG.sub(user_flag, text)
        text = _USERINFO.sub(userinfo, text)
        if cut and depth == 0:
            # Only where the text really was cut, and only at its very end: a
            # complete ``http://host:8080`` at the end of a short text is an
            # address and a port, not a user and half a password.
            text = _USERINFO_CUT.sub(userinfo, text)
        return text

    out = by_name(out)
    # After the name rules, so an address a credential or proxy slot already
    # masked is not counted twice; on what was read, which runs past the
    # limit, so an address the limit cuts through is replaced whole first.
    out = private_addresses(out, tally)
    return out if limit is None else out[:max(0, limit)]


def shown_arguments(value, *, secrets: Iterable[str] | None = None, tally: Counter | None = None,
                    limit: int | None = None, site: SiteAddresses | None = None):
    """A tool call's recorded arguments, redacted leaf by leaf, in the same structure.

    Each string is redacted as :func:`shown` would, and a string held under a
    key whose name says it is a credential is masked whole. Done on the
    structure and not on its JSON text: in JSON a newline is two characters,
    and a rule that reads up to the end of a word then reads
    ``start_new_session=True,\\n`` as a seven-character value (measured: 18
    such slots across this site's recorded runs).

    ``limit`` bounds each string: a longer one is cut there and says how much
    of it is not shown (a file's whole content is an argument too).
    """
    held = failure_text.secret_values() if secrets is None else secrets
    if isinstance(value, str):
        kept = shown(value, secrets=held, tally=tally, limit=limit, site=site)
        if limit is not None and len(value) > limit:
            kept += "… (+%d chars)" % (len(value) - limit)
        return kept
    if isinstance(value, list):
        return [shown_arguments(item, secrets=held, tally=tally, limit=limit, site=site) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            kind = masks(str(key), item) if isinstance(item, str) else None
            if kind is not None:
                if tally is not None:
                    tally[(kind, str(key).lstrip("-").upper())] += 1
                out[key] = failure_text.REDACTED
            else:
                out[key] = shown_arguments(item, secrets=held, tally=tally, limit=limit, site=site)
        return out
    return value
