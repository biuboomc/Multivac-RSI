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

import re
from collections import Counter
from collections.abc import Iterable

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
#: list has ``pwd`` (it is the shell's working directory far more often than a
#: password), ``keys`` or ``tokens`` (``sort_keys``, ``max_tokens``): each of
#: those would blank ordinary code to catch a spelling no recorded command of
#: this site has used.
GLUED_WORDS = ("password", "passwd", "token", "secret", "apikey", "credential")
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
#: ``NAME=value`` / ``name = "value"``: an identifier, ``=``, one shell word or
#: one quoted string, all on one line.
_ASSIGNMENT = re.compile(
    r"""(?<![A-Za-z0-9_$.\-])([A-Za-z_][A-Za-z0-9_]*)([ \t]?=[ \t]?)("[^"\n]*"|'[^'\n]*'|[^\s;&|"'`()]+)""")
#: ``--name value`` / ``--name=value``.
_FLAG = re.compile(
    r"""(?<![A-Za-z0-9_\-])(--[A-Za-z][A-Za-z0-9_\-]*)(=|[ \t]+)("[^"\n]*"|'[^'\n]*'|[^\s;&|"'`\-][^\s;&|"'`]*)""")
#: ``"name": "value"`` / ``'name': 'value'``.
_FIELD = re.compile(r"""(["'])([A-Za-z_][A-Za-z0-9_\-]*)\1([ \t]*:[ \t]*)("[^"\n]*"|'[^'\n]*')""")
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
    r"""(\bcurl\b[^\n;&|]*?[ \t])(-u|--user)(=|[ \t]+)("[^"\n]*"|'[^'\n]*'|[^\s;&|"'`]+)""")
#: ``scheme://user:password@host``.
_USERINFO = re.compile(r"""([A-Za-z][A-Za-z0-9+.\-]*://)([^\s/@:"'`]+):([^\s/@"'`]+)@""")
#: What an address looks like: a URL, or ``host:port``.
_ADDRESS = re.compile(r"://|^[A-Za-z0-9.\-]+:\d{2,5}$")

#: How a masked slot is tallied, by what its name says it holds.
PROXY, CREDENTIAL, SESSION = "proxy", "credential", "session"
#: How far past a limit the name rules still read, so that a value which
#: starts just inside the limit is seen whole enough to be recognised (and
#: masked) rather than shown as its first few characters.
LOOKAHEAD = 256


def _unquoted(value: str) -> str:
    return value[1:-1] if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'" else value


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
    keyword argument there is -- names nothing.
    """
    parts = _parts(name)
    if not parts or name.lstrip("-") == "key":
        return None
    if COOKIE_WORDS.intersection(parts):
        return SESSION
    if parts[-1] in CREDENTIAL_WORDS or parts[-1].endswith(GLUED_WORDS):
        return CREDENTIAL
    if "proxy" in parts or "proxies" in parts:
        if len(parts) == 1 or NETWORK_WORDS.intersection(parts):
            return PROXY
    return None


def masks(name: str, value: str) -> str | None:
    """The class ``name`` gives its slot when ``value`` is one to mask there, else None.

    A value is masked when the name asks for it, it is long enough to be a
    secret, and it is not merely a reference (``$DRIVER_KEY``). The one test
    of a value's content is for a bare ``proxy``: research text uses the word
    for a stand-in, so there the value must also be an address.
    """
    kind = name_class(name)
    inner = _unquoted(value)
    if kind is None or len(inner) < failure_text.MIN_SECRET_LENGTH or inner.startswith("$"):
        return None
    if kind == PROXY and len(_parts(name)) == 1 and not _ADDRESS.search(inner):
        return None
    return kind


def shown(text, *, secrets: Iterable[str] | None = None, tally: Counter | None = None,
          limit: int | None = None) -> str:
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
    characters. Secrets are still removed by value from the whole text first,
    so no cut can leave half of one behind.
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

    if limit is not None:
        out = out[:max(0, limit) + LOOKAHEAD]

    def note(kind, name):
        if tally is not None:
            tally[(kind, name.lstrip("-").upper())] += 1

    def assignment(match):
        name, equals, value = match.group(1), match.group(2), match.group(3)
        # ``token=make_token(user)`` is a call, not a credential: the value
        # pattern stops at the parenthesis, which is how it is told apart.
        called = match.string[match.end():match.end() + 1] == "("
        # A trailing comma separates arguments and is not part of the value.
        tail = "," if value.endswith(",") and value[0] not in "\"'" else ""
        kind = None if called else masks(name, value[:len(value) - len(tail)])
        if kind is None:
            return match.group(0)
        note(kind, name)
        return name + equals + failure_text.REDACTED + tail

    def flag(match):
        name, gap, value = match.group(1), match.group(2), match.group(3)
        kind = masks(name, value)
        if kind is None:
            return match.group(0)
        note(kind, name)
        return name + gap + failure_text.REDACTED

    def field(match):
        quote, name, colon, value = match.group(1), match.group(2), match.group(3), match.group(4)
        kind = masks(name, value)
        if kind is None:
            return match.group(0)
        note(kind, name)
        return quote + name + quote + colon + value[0] + failure_text.REDACTED + value[-1]

    def headers(text):
        """Mask a credential header's whole value: to its closing quote, else to the end of the line.

        The whole value and not one word of it. ``Authorization: Digest
        username="u", response="..."`` carries its credential four words in,
        and a rule that masked the first word after ``Bearer`` or ``Basic``
        left ``Token <key>`` untouched and turned ``ApiKey <key>`` into
        ``[REDACTED] <key>`` -- worse than nothing, since the line then looks
        handled. Whether to mask is decided by the first word after an
        optional scheme word: long enough to be a secret and not a reference.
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
            first = words[0] if words else ""
            if (len(first) < failure_text.MIN_SECRET_LENGTH or first.startswith("$")
                    or first.startswith(failure_text.REDACTED)):
                continue
            kept.append(text[done:start + value_at] + failure_text.REDACTED)
            done = end
            note(kind, name)
        kept.append(text[done:])
        return "".join(kept)

    def user_flag(match):
        before, flag, gap, value = match.group(1), match.group(2), match.group(3), match.group(4)
        quote = value[0] if value[0] in "\"'" and value[-1] == value[0] and len(value) >= 2 else ""
        user, colon, password = _unquoted(value).partition(":")
        if (not colon or len(password) < failure_text.MIN_SECRET_LENGTH or password.startswith("$")
                or password == failure_text.REDACTED):
            return match.group(0)
        note(CREDENTIAL, "USER")
        return before + flag + gap + quote + user + ":" + failure_text.REDACTED + quote

    def userinfo(match):
        if match.group(3).startswith("$") or match.group(3) == failure_text.REDACTED:
            return match.group(0)
        note(CREDENTIAL, "URL_USERINFO")
        return match.group(1) + match.group(2) + ":" + failure_text.REDACTED + "@"

    out = _ASSIGNMENT.sub(assignment, out)
    out = _FLAG.sub(flag, out)
    out = _FIELD.sub(field, out)
    out = headers(out)
    out = _USER_FLAG.sub(user_flag, out)
    out = _USERINFO.sub(userinfo, out)
    return out if limit is None else out[:max(0, limit)]


def shown_arguments(value, *, secrets: Iterable[str] | None = None, tally: Counter | None = None,
                    limit: int | None = None):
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
        kept = shown(value, secrets=held, tally=tally, limit=limit)
        if limit is not None and len(value) > limit:
            kept += "… (+%d chars)" % (len(value) - limit)
        return kept
    if isinstance(value, list):
        return [shown_arguments(item, secrets=held, tally=tally, limit=limit) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            kind = masks(str(key), item) if isinstance(item, str) else None
            if kind is not None:
                if tally is not None:
                    tally[(kind, str(key).lstrip("-").upper())] += 1
                out[key] = failure_text.REDACTED
            else:
                out[key] = shown_arguments(item, secrets=held, tally=tally, limit=limit)
        return out
    return value
