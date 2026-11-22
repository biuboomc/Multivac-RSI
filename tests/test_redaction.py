"""A command line or a tool's arguments is shown with its words kept and its credentials gone."""

from __future__ import annotations

from collections import Counter

import pytest

from multivac_rsi import redaction
from multivac_rsi.redaction import masks, name_class, shown, shown_arguments
from multivac_rsi.run_facts import command_text


@pytest.mark.parametrize("name,holds", [
    ("OPENAI_API_KEY", "credential"), ("HF_TOKEN", "credential"), ("api_key", "credential"),
    ("apiKey", "credential"), ("clientSecret", "credential"), ("password", "credential"),
    ("--api-key", "credential"), ("x-api-key", "credential"), ("Authorization", "credential"),
    ("RSI_DRIVER_KEY", "credential"), ("KEY", "credential"),
    ("NO_PROXY", "proxy"), ("https_proxy", "proxy"), ("--proxy", "proxy"), ("proxy_url", "proxy"),
    ("RSI_DRIVER_PROXY_SCOPE_ID", "proxy"), ("ALL_PROXY", "proxy"), ("--proxy-server", "proxy"),
    ("Cookie", "session"), ("set-cookie", "session"),
    # A name is read as "whose what": these are a mode, a count, a path, a tokenizer.
    ("KEY_MODE", None), ("MAX_TOKENS", None), ("max_tokens", None), ("token_count", None),
    ("--key-file", None), ("private_key_path", None), ("TOKENIZER", None), ("tokenizer", None),
    ("sort_keys", None), ("--max-tokens", None), ("SESSION_ID", None), ("AUTHOR", None),
    # Research says "proxy" for a stand-in; only a network word beside it makes it a setting.
    ("proxy_set", None), ("PROXY_N", None), ("proxy_metric", None),
    # A session is not a credential: ``start_new_session=True`` is a subprocess argument.
    ("session", None), ("start_new_session", None), ("SESSION", None),
    # A name that says both is the credential of an authenticated proxy.
    ("Proxy-Authorization", "credential"), ("proxy_password", "credential"), ("PROXY_TOKEN", "credential"),
    ("proxy_auth", "credential"), ("PROXY_SECRET", "credential"),
    # Written as one word.
    ("PGPASSWORD", "credential"), ("DBPASSWORD", "credential"), ("AUTHTOKEN", "credential"),
    ("clientsecret", "credential"), ("SECRETS", "credential"), ("PASSWORDS", "credential"),
    # ...but nothing ordinary: these end in "key", are the working directory, or are plurals of code words.
    ("monkey", None), ("hotkey", None), ("PWD", None), ("OLDPWD", None), ("API_KEYS", None), ("TOKENS", None),
    # ``pwd`` after another word is a password, unless that word says it is a directory after all.
    ("MYSQL_PWD", "credential"), ("DB_PWD", "credential"), ("pwd_output", None), ("OLD_PWD", None),
    ("DB_OLD_PWD", "credential"), ("DB_PREV_PWD", "credential"), ("OLDPWD", None), ("PWD", None),
    # A harmless word does not excuse a name that says secret elsewhere.
    ("secret_cache_key", "credential"), ("SECRET_CACHE_KEY", "credential"), ("private_sort_key", "credential"),
    ("cache_key", None), ("tokenizer_cache_key", None),
    # This platform's own keys, and any key nobody has listed as harmless.
    ("RSI_DRIVER_KEY", "credential"), ("RSI_BRAINBOX_KEY", "credential"), ("tensoris_driver_key", "credential"),
    ("FOO_KEY", "credential"), ("fooKey", "credential"), ("--foo-key", "credential"),
    ("access_token", "credential"), ("refresh_token", "credential"), ("id_token", "credential"),
    ("HF_TOKEN", "credential"),
    # The commonest keyword argument there is.
    ("key", None),
])
def test_a_name_says_what_its_slot_holds(name, holds):
    assert name_class(name) == holds


@pytest.mark.parametrize("text,expected", [
    # An Agent's own code keeps its words.
    ("KEY_MODE = 'fitted' ; MAX_TOKENS=100000 ; rows.sort(key=itemgetter(1))",
     "KEY_MODE = 'fitted' ; MAX_TOKENS=100000 ; rows.sort(key=itemgetter(1))"),
    ("json.dumps(x, sort_keys=True); tokenizer=AutoTokenizer.from_pretrained('m'); run(--max-tokens 4096)",
     "json.dumps(x, sort_keys=True); tokenizer=AutoTokenizer.from_pretrained('m'); run(--max-tokens 4096)"),
    # A reference says where a secret comes from and is not one; a call is not a value.
    ("API_KEY=$DRIVER_KEY ./go; token = make_token(user)", "API_KEY=$DRIVER_KEY ./go; token = make_token(user)"),
    # Every way a credential is handed over on a command line.
    ("client = OpenAI(api_key=\"abcdefgh\", base_url=url)", "client = OpenAI(api_key=[REDACTED], base_url=url)"),
    ("f(token=abcdefgh, n=3)", "f(token=[REDACTED], n=3)"),
    ("tool --api-key abcdefgh --token=abcdefgh --key-file /a/b.pem", "tool --api-key [REDACTED] --token=[REDACTED] --key-file /a/b.pem"),
    ("curl -d '{\"api_key\": \"abcdefgh\", \"model\": \"some-model\"}'", "curl -d '{\"api_key\": \"[REDACTED]\", \"model\": \"some-model\"}'"),
    ("curl -H \"x-api-key: abcdefgh\" -H 'Cookie: sid=abcdefgh'", "curl -H \"x-api-key: [REDACTED]\" -H 'Cookie: [REDACTED]'"),
    ("git clone https://user:abcdefgh@example.invalid/r.git", "git clone https://user:[REDACTED]@example.invalid/r.git"),
    ("export http_proxy='http://10.0.0.1:3128' NO_PROXY=localhost,10.0.0.1,.svc",
     "export http_proxy=[REDACTED] NO_PROXY=[REDACTED]"),
    # Too short to be a secret: an ordinary word is left alone.
    ("password=no token=yes", "password=no token=yes"),
    # Each of these was blanked by an earlier, wider rule on a recorded run of this site.
    ("# Simulated session: exercising the installed skill", "# Simulated session: exercising the installed skill"),
    ("- KEY: deviations (hand-typed table)", "- KEY: deviations (hand-typed table)"),
    ("# quick proxy: priority encoder in Verilog", "# quick proxy: priority encoder in Verilog"),
    ("PROXY = \"/workspace/assets/policy_start\"", "PROXY = \"/workspace/assets/policy_start\""),
    ("Proxy = dev-128 rows; Formal = 413 rows", "Proxy = dev-128 rows; Formal = 413 rows"),
    ("if not token:\n            continue\n        value = float(token)", "if not token:\n            continue\n        value = float(token)"),
    ("echo \"---token boundaries\"; echo \"---proxy rows\"", "echo \"---token boundaries\"; echo \"---proxy rows\""),
    ("subprocess.Popen(cmd, start_new_session=True,\n    env=env)", "subprocess.Popen(cmd, start_new_session=True,\n    env=env)"),
    # A bare proxy whose value is an address is a network setting after all.
    ("requests.get(url, proxy=\"http://10.0.0.1:3128\") ; PROXY=10.0.0.1:3128 ./go",
     "requests.get(url, proxy=[REDACTED]) ; PROXY=[REDACTED] ./go"),
])
def test_a_shown_text_keeps_its_words_and_loses_its_credentials(text, expected):
    assert shown(text, secrets=()) == expected
    # The console's own command text is the same function.
    assert command_text(text) == shown(text)


def test_a_call_s_arguments_are_redacted_before_they_become_text():
    """In JSON a newline is two characters, and a word-shaped rule then reads past the comma."""
    arguments = {"command": "python3 - <<'PY'\nsubprocess.Popen(cmd, start_new_session=True,\n    env=env)\nPY",
                 "api_key": "abcdefgh12345", "env": {"HTTPS_PROXY": "http://10.0.0.1:3128", "LANG": "C.UTF-8"},
                 "notes": ["token=abcdefgh12345", 7], "timeout": 30}
    tally = Counter()
    redacted = shown_arguments(arguments, secrets=(), tally=tally)
    assert redacted == {
        "command": arguments["command"], "api_key": "[REDACTED]",
        "env": {"HTTPS_PROXY": "[REDACTED]", "LANG": "C.UTF-8"}, "notes": ["token=[REDACTED]", 7], "timeout": 30}
    assert dict(tally) == {("credential", "API_KEY"): 1, ("proxy", "HTTPS_PROXY"): 1, ("credential", "TOKEN"): 1}
    assert masks("api_key", "abcdefgh12345") == "credential" and masks("api_key", "$KEY_FROM_ENV") is None
    assert masks("proxy", "dev-128-rows") is None and masks("proxy", "http://10.0.0.1:1") == "proxy"


def test_a_limit_bounds_the_work_and_never_shows_the_head_of_a_secret():
    """Only what will be shown is read by the name rules; by value still covers all of it."""
    secret = "s3cr3t-value-of-this-test"
    long = "echo start; " + "x" * 5000 + " API_KEY=abcdefgh12345 tail " + secret
    assert shown(long, secrets=(secret,), limit=40) == ("echo start; " + "x" * 5000)[:40]
    # A value that begins just inside the limit is still recognised, and masked.
    text = "run --flag 1 API_KEY=abcdefgh12345 and then more"
    for limit in range(len("run --flag 1 API_KEY="), len(text) + 1):
        kept = shown(text, secrets=(), limit=limit)
        assert len(kept) <= limit and "abcd" not in kept, (limit, kept)
        assert kept == "run --flag 1 API_KEY=[REDACTED] and then more"[:limit]
    # By value, a secret that straddles the limit is gone whole, not cut in half.
    straddling = "0123456789 " + secret + " after"
    for limit in range(8, 30):
        assert "s3cr" not in shown(straddling, secrets=(secret,), limit=limit)
    # Megabytes cost what is shown of them: the name rules never read past the
    # limit and its look-ahead. Said by what they counted, not by a stopwatch.
    from multivac_rsi.redaction import LOOKAHEAD
    inside, beyond = Counter(), Counter()
    slot = " API_KEY=abcdefgh12345 "
    shown("x" * 100 + slot + "y" * 5000, secrets=(), tally=inside, limit=4000)
    shown("x" * (4000 + LOOKAHEAD) + slot + "y" * 5000, secrets=(), tally=beyond, limit=4000)
    assert dict(inside) == {("credential", "API_KEY"): 1} and dict(beyond) == {}
    huge = "cat > f <<'EOF'\n" + ("key = value; token: x\n" * 200000) + "EOF"
    assert len(shown(huge, secrets=(), limit=4000)) == 4000
    # A structure's long strings are cut one by one, and say so.
    kept = shown_arguments({"content": "y" * 50, "path": "/a/b"}, secrets=(), limit=20)
    assert kept == {"content": "y" * 20 + "… (+30 chars)", "path": "/a/b"}


def test_redacting_twice_changes_nothing_more():
    text = ("HTTPS_PROXY=http://10.0.0.1:1 curl -H 'Authorization: Bearer abcdefgh' "
            "https://u:abcdefgh@h/ --api-key abcdefgh -d '{\"token\": \"abcdefgh\"}'")
    once = shown(text, secrets=())
    assert shown(once, secrets=()) == once and "abcdefgh" not in once


#: A value that must never reach a screen, in every way a command line hands one
#: over. The table is the set of shapes, not the result of one search: each row
#: was once shown as typed by some version of this rule (two independent reviews
#: of it listed them), and "search the output for the real keys" could not have
#: found any, because no recorded command of this site contains one.
KEY = "sk-FAKEFAKEFAKE1234"
#: A synthetic secret of letters and digits only: nothing in it says "value" rather than "variable name".
WORDLIKE = "hunterzFAKEsecretvalue"
HIDDEN = [
    "AWS_SECRET_ACCESS_KEY=" + KEY, "PGPASSWORD=" + KEY, "DBPASSWORD=" + KEY, "AUTHTOKEN=" + KEY,
    "password=" + KEY, "Api_Key=" + KEY, "SECRETS=" + KEY, "PASSWORDS=" + KEY,
    "HTTPS_PROXY=http://198.51.100.7:3128/" + KEY, "https_proxy=http://198.51.100.7:3128/" + KEY,
    "--api-key " + KEY, "--api-key=" + KEY, "--token " + KEY,
    "https://alice:%s@registry.invalid/x" % KEY,
    "curl -u alice:" + KEY, "curl --user 'alice:%s' https://x.invalid" % KEY,
    "curl -sS --retry 3 -u alice:%s -o out.json https://x.invalid" % KEY,
    '-H "X-Api-Key: %s"' % KEY,
    '-H "Authorization: Bearer %s"' % KEY, '-H "Authorization: Basic %s"' % KEY,
    '-H "Authorization: Token %s"' % KEY, "-H 'Authorization: ApiKey %s'" % KEY,
    "-H 'Authorization: DPoP %s'" % KEY, "-H 'Authorization: %s'" % KEY,
    '-H "Authorization: Digest username=\\"alice\\", realm=\\"r\\", response=\\"%s\\"" https://x.invalid' % KEY,
    "-H 'Authorization: Digest username=\"alice\", response=\"%s\"'" % KEY,
    '-H "Proxy-Authorization: Basic %s"' % KEY,
    "proxy_password=" + KEY, "PROXY_TOKEN=" + KEY, "proxy_auth=" + KEY, "PROXY_SECRET=" + KEY,
    "printf 'GET / HTTP/1.1\nAuthorization: Token %s\nHost: x\n'" % KEY,
    "Cookie: session=%s; theme=dark" % KEY,
    "client = Client(api_key=\"%s\")" % KEY, "requests.get(u, headers={\"Authorization\": \"Token %s\"})" % KEY,
    # A dotted credential among commas: a value with no symbol in it (shaped like a variable name, which is
    # what a tuple exemption let through), a comma inside a value, and a list item between two others.
    "first, cfg.password=%s, last" % WORDLIKE, "x, a.token = %s, y" % WORDLIKE,
    "app.password=hunter,2FAKEsecretvalue", "app.token=abc,defFAKEghijklmno",
    "app.user=me, app.token=%s, app.host=h" % WORDLIKE,
]
#: Text that looks like one of those and is not. Each must come back exactly as typed.
KEPT = [
    "sort_keys=True", "--max-tokens 4096", "author=someone_else", "--keyboard us-intl", "token_budget=100000",
    "KEY_MODE = 'fitted'", "tokenizer=AutoTokenizer.from_pretrained('m')", "proxy_metric=0.5123",
    'PROXY = "dev-128"', "ssh -o StrictHostKeyChecking=no host", "Content-Type: application/json",
    "X-Request-Id: 1234567890", "--secret-dir /x/y/z", "DRIVER_KEY=$RSI_DRIVER_KEY",
    "if not token:\n    continue", "token=make_token(u)", "--sort-keys always", "token_count=1234567",
    "Authorization: see the runbook", "echo password: >&2", "PWD=/workspace/somewhere",
    "OLDPWD=/workspace/elsewhere", "docker run -u 1000:1000 image", "sudo -u postgres psql",
    "python -u script.py", "sort -u file.txt", "monkey=banana123", "max_tokens=100000",
    "date -u +%H:%M:%SZ", "ts=$(date -u +%Y-%m-%dT%H:%M:%SZ); echo \"[$ts] waiting\"",
    "curl -s https://x.invalid | sort -u -t: -k1,1 > hosts.txt", "chown -R -u alice:developers /srv",
    "RSI_MAX_TOKENS=131072", '-H "Authorization: Bearer $TOKEN"', "curl -u $USER:$PASSWORD https://x.invalid",
]
#: Two shapes this rule knowingly does not catch by name, written down so that
#: nobody reads the tables above as covering them. A plural of ``key`` would take
#: ``--sort-keys ascending`` with it, and a name that says nothing has nothing to
#: be read. Both are still removed when the value is one this process holds.
#: What the name rule does not catch, on purpose or by its nature. Each of
#: these is listed in docs/MONITOR_CONSOLE.md ("命令原文与脱敏") as shown as
#: typed unless the console itself holds the value; keep the two in step.
NOT_BY_NAME = [
    # A name that does not say it holds a credential (plurals included: ``sort_keys``, ``max_tokens``).
    "API_KEYS=" + KEY, "OPENAI_ORG=" + KEY, "export X=" + KEY,
    # No name at all: a positional argument, an echo, a single-dash option.
    "tool " + KEY, "echo " + KEY, "mysql -u root -p" + KEY, "sshpass -p " + KEY + " ssh host",
    # A header whose name is neither one of the four nor hyphenated.
    "curl -H 'apikey: %s' https://x.invalid" % KEY,
    # A name on the harmless list, whatever it holds.
    "cache_key=" + KEY,
    # A name that is a place word and ``pwd`` and nothing else: a directory.
    "OLD_PWD=" + KEY,
    # An option written as a switch: ``--no-...`` never takes a value.
    "tool --no-verify-token " + KEY,
]

#: What a tool's output or the Agent's own words show as written: one example
#: of each family in docs/ACTIVITY.md ("送上屏的输出和文字里，什么仍然可见").
#: A rule that starts catching one of these turns this red; the page must
#: then say so.
STILL_SHOWN_IN_OUTPUT = [
    # 1. No name beside it: a bare line, a token in a table, the Agent repeating what it read.
    # Of no published shape: a credential with a known prefix is hidden (TOKEN_SHAPES below).
    KEY + "\n", "| API key | " + KEY + " |", "The key in that file is " + KEY + ".",
    # 2. A space between the name and the value, in a sentence and not as netrc writes it --
    # nor a lone netrc line with no ``machine`` or ``login`` keyword in the text.
    "The password " + KEY + " still works.", "passwd " + KEY,
    # 3. An unquoted name and a colon, not one to a line as YAML writes it: prose, inline, ``.pgpass``.
    "config = {api_key: " + KEY + "}", "API key: " + KEY, "db.example.invalid:5432:app:me:" + KEY,
    # ... and one to a line, where the name is the bare ``key`` (a Kubernetes secret's commonest
    # field), dotted, or not a credential word: these are visible in every form.
    "key: " + KEY, "tls.key: " + KEY, "privatekey: " + KEY, "keyfile: " + KEY,
    # 4. A dot in the name whose last part is not exactly a credential word.
    "app.db_password=" + KEY,
    # 5. A dotted credential whose value itself holds a comma and a space: hidden only up to the comma
    # (a pair: the text, and what is shown of it).
    ("app.password=%s, %s" % (KEY[:8], KEY[8:]), "app.password=[REDACTED], " + KEY[8:]),
]


@pytest.mark.parametrize("item", STILL_SHOWN_IN_OUTPUT)
def test_what_an_output_still_shows_as_written_is_caught_only_by_value(item):
    text, want = item if isinstance(item, tuple) else (item, item)
    assert shown(text, secrets=()) == want
    # By value, what is left visible goes too: the whole key, or for the half-hidden entry the half after ", ".
    left = KEY[8:] if isinstance(item, tuple) else KEY
    assert left in want and left not in shown(text, secrets=(left,))


def test_exactly_one_entry_is_shown_only_in_part():
    # A (text, shown) pair is a deliberate exception to "shown as written"; one more must be added on purpose.
    assert sum(isinstance(i, tuple) for i in STILL_SHOWN_IN_OUTPUT) == 1


@pytest.mark.parametrize("text", HIDDEN)
def test_every_way_of_handing_over_a_credential_is_masked(text):
    kept = shown(text, secrets=())
    assert "FAKE" not in kept and "[REDACTED]" in kept, kept
    # A masked line is not a half-masked line: nothing of the value is left beside the mark.
    assert KEY[:6] not in kept and KEY[-6:] not in kept
    assert shown(kept, secrets=()) == kept


@pytest.mark.parametrize("text", KEPT)
def test_text_that_only_looks_like_a_credential_is_left_as_typed(text):
    assert shown(text, secrets=()) == text


@pytest.mark.parametrize("text", NOT_BY_NAME)
def test_what_the_name_rule_does_not_catch_is_still_caught_by_value(text):
    assert shown(text, secrets=()) == text
    assert KEY not in shown(text, secrets=(KEY,))


@pytest.mark.parametrize("text,tally_wanted", [
    ('cookie: "[REDACTED]"', {}),                        # already masked: no secret to count
    ('cookie: "abcd"', {}), ('authorization: "abcd"', {}), ('x-api-key: "abcd"', {}),  # too short, quotes or not
])
def test_a_quoted_header_value_is_judged_without_its_quotes(text, tally_wanted):
    tally = Counter()
    assert shown(text, secrets=(), tally=tally) == text
    assert dict(tally) == tally_wanted


def test_a_quoted_header_value_one_to_a_line_is_masked_and_counted_once():
    # The YAML rule masks it first; the header rule then sees a quoted "[REDACTED]" and leaves it.
    tally = Counter()
    assert shown('cookie: "hunter2secretvalue"', secrets=(), tally=tally) == 'cookie: "[REDACTED]"'
    assert dict(tally) == {(redaction.SESSION, "COOKIE"): 1}


def test_a_header_s_whole_value_is_masked_and_its_neighbours_are_not():
    text = ('curl -H "Accept: text/plain" -H "Authorization: Digest username=\\"u\\", response=\\"%s\\"" '
            '-H "X-Trace: on" https://x.invalid' % KEY)
    assert shown(text, secrets=()) == ('curl -H "Accept: text/plain" -H "Authorization: Digest [REDACTED]" '
                                       '-H "X-Trace: on" https://x.invalid')
    # With no quote around it, a header runs to the end of its line and no further.
    assert shown("Authorization: Token %s extra\nHost: x.invalid" % KEY, secrets=()) == (
        "Authorization: Token [REDACTED]\nHost: x.invalid")
    # The scheme word alone is not masked in place of the key (it once was).
    assert shown("Authorization: ApiKey " + KEY, secrets=()) == "Authorization: ApiKey [REDACTED]"


@pytest.mark.parametrize("arguments,expected", [
    ({"PGPASSWORD": KEY}, {"PGPASSWORD": "[REDACTED]"}),
    ({"Proxy-Authorization": "Basic " + KEY}, {"Proxy-Authorization": "[REDACTED]"}),
    ({"headers": {"Authorization": "Token " + KEY, "Accept": "text/plain"}},
     {"headers": {"Authorization": "[REDACTED]", "Accept": "text/plain"}}),
    ({"env": {"proxy_password": KEY, "LANG": "C.UTF-8"}}, {"env": {"proxy_password": "[REDACTED]", "LANG": "C.UTF-8"}}),
    ({"command": "curl -u alice:%s https://x.invalid" % KEY}, {"command": "curl -u alice:[REDACTED] https://x.invalid"}),
    ({"key": "column_name", "PWD": "/workspace/somewhere"}, {"key": "column_name", "PWD": "/workspace/somewhere"}),
])
def test_a_structure_of_arguments_loses_the_same_shapes(arguments, expected):
    assert shown_arguments(arguments, secrets=()) == expected


#: The harmless list, written out here a second time on purpose. Each entry is
#: a decision to show a slot; removing one from the code, or adding one to it,
#: without the same change here fails
#: ``test_the_harmless_list_is_exactly_what_was_decided``.
HARMLESS = {
    "key": ("cache", "primary", "foreign", "composite", "natural", "surrogate", "unique", "partition", "shard",
            "routing", "sort", "sorting", "order", "group", "grouping", "join", "merge", "dedup", "idempotency",
            "row", "column", "field", "index", "dict", "map", "lookup", "object", "bucket", "record", "entry",
            "item", "metric", "best", "stem", "water", "plan"),
    "token": ("eos", "bos", "pad", "unk", "sep", "cls", "mask", "special"),
}
#: Words that may never stand on the harmless list: before ``key`` or
#: ``token`` each of them names a secret. ``secret_key`` and ``private_key``
#: look like configuration names, which is exactly why they are pinned.
NEVER_HARMLESS = {
    "key": ("secret", "private", "access", "api", "master", "signing", "sign", "encryption", "encrypt", "decryption",
            "hmac", "hash", "session", "client", "service", "license", "ssh", "gpg", "pgp", "deploy", "auth",
            "driver", "brainbox", "openai", "anthropic", "account", "app", "admin", "root", "user", "aws", "gcp",
            "azure", "jwt", "webhook", "bot", "consumer", "subscription", "tensoris", "foo"),
    "token": ("access", "refresh", "id", "auth", "bearer", "session", "api", "hf", "github", "gitlab", "slack",
              "csrf", "jwt", "oauth", "personal", "bot", "service", "user", "admin", "new", "next", "page",
              "registry", "npm", "pypi", "deploy", "driver", "foo"),
}


#: ``pwd`` after one of these, and nothing else in the name, is a directory.
DIRECTORY_WORDS = ("old", "cur", "current", "orig", "original", "prev", "previous", "start", "initial", "base",
                   "work", "working")


def test_the_directory_words_are_exactly_what_was_decided():
    assert set(redaction.PWD_PLACES) == set(DIRECTORY_WORDS)


@pytest.mark.parametrize("place", DIRECTORY_WORDS)
def test_pwd_after_a_place_is_a_directory_only_when_that_is_the_whole_name(place):
    for name in (place + "_pwd", (place + "_pwd").upper(), place + "Pwd"):
        assert name_class(name) is None, name
    # Anything more in front, and it is somebody's previous password.
    for name in ("db_" + place + "_pwd", "MYSQL_" + (place + "_pwd").upper(), "--db-" + place + "-pwd"):
        assert name_class(name) == "credential", name
    assert "a-value-long-enough" not in shown("DB_%s_PWD=a-value-long-enough" % place.upper(), secrets=())


@pytest.mark.parametrize("word,before", sorted((word, before) for word, listed in HARMLESS.items()
                                               for before in listed))
def test_a_harmless_word_never_excuses_a_name_that_says_secret(word, before):
    """``secret_cache_key`` was masked at 805fffd0 and shown once ``cache`` was listed."""
    for said in ("secret", "private", "password", "api", "access", "passwd", "credential", "auth", "dbpassword"):
        for name in ("%s_%s_%s" % (said, before, word), ("%s_%s_%s" % (said, before, word)).upper(),
                     "%s_x_%s_%s" % (said, before, word), "db_%s_%s_%s" % (said, before, word)):
            assert name_class(name) == "credential", name
    typed = "secret_%s_%s = \"a-value-long-enough\"" % (before, word)
    assert "a-value-long-enough" not in shown(typed, secrets=())


def test_the_harmless_list_is_exactly_what_was_decided():
    assert {word: set(listed) for word, listed in redaction.BENIGN_BEFORE.items()} == \
        {word: set(listed) for word, listed in HARMLESS.items()}
    for word, listed in redaction.BENIGN_BEFORE.items():
        for before, why in listed.items():
            assert isinstance(why, str) and len(why) > 10, (word, before)


@pytest.mark.parametrize("word,before", sorted((word, before) for word, listed in NEVER_HARMLESS.items()
                                               for before in listed))
def test_a_word_that_names_a_secret_never_excuses_a_key(word, before):
    assert before not in redaction.BENIGN_BEFORE.get(word, {})
    for name in (before + "_" + word, (before + "_" + word).upper(), before + word.capitalize(),
                 "--" + before + "-" + word, "RSI_" + (before + "_" + word).upper()):
        assert name_class(name) == "credential", name
    typed = "%s_%s = \"a-value-long-enough\"" % (before, word)
    assert "a-value-long-enough" not in shown(typed, secrets=())


@pytest.mark.parametrize("word,before", sorted((word, before) for word, listed in HARMLESS.items()
                                               for before in listed))
def test_every_listed_harmless_name_is_left_alone_in_every_spelling(word, before):
    """Each member of the list, through the classifier and through the rule: a list is only what is tested of it."""
    for name in (before + "_" + word, (before + "_" + word).upper(), before + word.capitalize(),
                 "--" + before + "-" + word):
        assert name_class(name) is None, name
    typed = "%s_%s = \"a-value-long-enough\"" % (before, word)
    assert shown(typed, secrets=()) == typed
    # The same word before anything else is no excuse: ``cache_password`` is a password.
    assert name_class(before + "_password") == "credential"


@pytest.mark.parametrize("text", [
    "MYSQL_PWD=" + KEY, "DB_PWD=" + KEY, "RSI_DRIVER_KEY=" + KEY, "RSI_BRAINBOX_KEY=" + KEY,
    "tensoris_driver_key=" + KEY, "FOO_KEY=" + KEY,
    "export OPENAI_API_KEY=\"%s\"" % KEY, "KEY=" + KEY, "tool --foo-key " + KEY,
    # A slot inside the value of a slot whose own name says nothing.
    "docker build --build-arg HF_TOKEN=%s ." % KEY, "docker build --build-arg \"HF_TOKEN=%s\" ." % KEY,
    "RUN=\"API_KEY=%s ./go\"" % KEY, "CMD='tool --token %s --verbose'" % KEY,
    "ENTRY=\"curl -H 'Authorization: Token %s' https://x.invalid\"" % KEY,
    "{\"cmd\": \"env DB_PASSWORD=%s psql\"}" % KEY,
    "OUTER=\"MIDDLE='INNER_TOKEN=%s'\"" % KEY,
    # A value that runs over lines is one value.
    "PRIVATE_KEY=\"-----BEGIN KEY-----\n%s\n-----END KEY-----\"\necho done" % KEY,
    "{\"private_key\": \"-----BEGIN KEY-----\n%s\n-----END KEY-----\"}" % KEY,
    # A value whose closing quote never comes is still a value.
    "API_KEY=\"" + KEY, "--api-key '" + KEY, "{\"api_key\": \"" + KEY, "curl -u \"alice:" + KEY,
    # A switch does not make the next slot its value.
    "tool --no-verify --token " + KEY,
    # A quote that closes a pattern, read as one that opens a value: the key
    # after it lay outside every match (the first two on one line already at
    # 805fffd0; the next line once values were let span lines).
    "grep -v 'TOKEN=' .env; export API_KEY='%s'" % KEY, "grep -v 'FOO=' .env; export API_KEY='%s'" % KEY,
    "grep -v 'COOKIE=' .env\nexport API_KEY='%s'" % KEY, "grep -v 'FOO=' .env\nexport API_KEY='%s'" % KEY,
    "grep -v \"TOKEN=\" .env; export API_KEY=\"%s\"" % KEY, "print(\"token=\", t); API_KEY=\"%s\"" % KEY,
    "grep -e '--token ' log; tool --token '%s'" % KEY, "grep '\"x\": ' f; d = {'y': 1, \"api_key\": \"%s\"}" % KEY,
    "tool --flag 'a API_KEY=' 'b'; tool --api-key '%s'" % KEY,
    # The same with a quoted field's name before the misread quote.
    "jq --arg p '\"api_key\": ' f; cfg = {\"api_key\": '%s'}" % KEY,
])
def test_more_ways_a_credential_is_handed_over(text):
    kept = shown(text, secrets=())
    assert "FAKE" not in kept and "[REDACTED]" in kept, kept
    assert shown(kept, secrets=()) == kept


@pytest.mark.parametrize("text", [
    "cache_key=\"user:42:profile\"", "primary_key = \"customer_id\"", "sort_key=created_at_desc",
    "partition_key=\"2026-11-21\"", "foreign_key='orders.customer_id'", "group_key=\"region/product\"",
    "row_key = f\"{tenant}#{stamp}\"", "idempotency_key=\"order-12345-attempt-2\"", "best_key = max(scores, key=scores.get)",
    "stem_key=\"layer4.conv1\"", "plan_key = \"baseline-v2\"", "eos_token=\"<|endoftext|>\"",
    "tokenizer.pad_token = tokenizer.eos_token", "pad_token=\"<|padding|>\"", "OLD_PWD=/workspace/elsewhere",
    "tool --no-auth disabled_now", "tool --no-token-check sometimes", "x = \"a: b = c -- d\"",
])
def test_ordinary_code_about_keys_and_tokens_is_left_as_typed(text):
    assert shown(text, secrets=()) == text


#: One long value in every form a pattern accepts it in. ``{}`` is where the
#: value goes; it is 600 characters, longer than the look-ahead, so that for
#: some limits its end lies beyond what the rules read.
VALUE = "S" * 600
FORMS = {
    "assignment, double-quoted": 'run API_KEY="{}" --go',
    "assignment, single-quoted": "run API_KEY='{}' --go",
    "assignment, bare": "run API_KEY={} --go",
    "assignment, spaced": 'api_key = "{}"\nprint(1)',
    "flag, double-quoted": 'tool --api-key "{}" file',
    "flag, single-quoted": "tool --api-key '{}' file",
    "flag, bare": "tool --api-key {} file",
    "flag with =, bare": "tool --api-key={} file",
    "flag with =, double-quoted": 'tool --api-key="{}" file',
    "field, double-quoted": 'curl -d \'{{"api_key": "{}", "n": 1}}\' https://x.invalid',
    "field, single-quoted": "cfg = {{'api_key': '{}', 'n': 1}}",
    "header, double-quoted": 'curl -H "Authorization: Bearer {}" https://x.invalid',
    "header, single-quoted": "curl -H 'X-Api-Key: {}' https://x.invalid",
    "header, bare line": "GET / HTTP/1.1\nAuthorization: Token {}\nHost: x.invalid",
    "header, no scheme": 'curl -H "Authorization: {}" https://x.invalid',
    "curl -u, double-quoted": 'curl -u "alice:{}" https://x.invalid',
    "curl -u, single-quoted": "curl -u 'alice:{}' https://x.invalid",
    "curl -u, bare": "curl -u alice:{} https://x.invalid",
    "curl --user=, bare": "curl --user=alice:{} https://x.invalid",
    "curl --user=, double-quoted": 'curl --user="alice:{}" https://x.invalid',
    "URL user-info": "git clone https://alice:{}@example.invalid/repo.git",
    "URL user-info, port and fragment": "pip install git+https://alice:{}@example.invalid:8443/r.git#egg=r",
    "URL user-info, quoted": 'git remote add o "https://alice:{}@example.invalid/r.git"',
    "after a quote that closes a pattern": "grep -v 'TOKEN=' .env; export API_KEY='{}'",
    "slot inside a double-quoted value": 'RUN="API_KEY={} ./go" make',
    "slot inside a flag's value": "docker build --build-arg HF_TOKEN={} .",
    "value over several lines": 'PRIVATE_KEY="-----BEGIN-----\n{}\n-----END-----"\necho done',
}


@pytest.mark.parametrize("form", sorted(FORMS))
def test_no_cut_shows_the_head_of_a_value_masked_by_name(form):
    """Every limit, for every form of value: the property the limit test's name states.

    That test tried every limit on a bare value and on a secret held by value,
    and a quoted value was cut open all the same: with its closing quote
    beyond what the rules read, no alternative of the pattern matched and the
    first ``limit`` characters of the value were shown. So this is the set of
    alternatives, each cut at every position.
    """
    text = FORMS[form].format(VALUE)
    whole = shown(text, secrets=())
    assert "SSSS" not in whole and "[REDACTED]" in whole, whole
    for limit in range(0, len(text) + 2):
        kept = shown(text, secrets=(), limit=limit)
        assert len(kept) <= limit
        assert "SSSS" not in kept, (form, limit, kept[-60:])
    # Past the end of the text a limit changes nothing.
    assert shown(text, secrets=(), limit=len(text) + redaction.LOOKAHEAD) == whole
    # And the structure's own cut is the same cut.
    for limit in (40, 300, 700):
        assert "SSSS" not in str(shown_arguments({"command": text, "n": 1}, secrets=(), limit=limit))


def test_a_slot_inside_a_value_is_masked_once_and_counted_once():
    tally = Counter()
    kept = shown('RUN="tool --token %s" OUT=\'API_KEY=%s\'' % (KEY, KEY), secrets=(), tally=tally)
    assert kept == 'RUN="tool --token [REDACTED]" OUT=\'API_KEY=[REDACTED]\''
    assert dict(tally) == {("credential", "TOKEN"): 1, ("credential", "API_KEY"): 1}
    # Nesting deeper than is read is left as typed rather than recursed into without end.
    deep = "a=" * 5000 + "x"
    assert shown(deep, secrets=()) == deep


def test_a_complete_address_at_the_end_of_a_short_text_is_not_half_a_password():
    """The rule for a URL cut inside its password applies only where the text was cut."""
    for text in ("curl http://localhost:8080", "wget https://example.invalid:8443/path", "open http://user:8080"):
        assert shown(text, secrets=()) == text
        assert shown(text, secrets=(), limit=len(text)) == text
        assert shown(text, secrets=(), limit=4000) == text


# ------------------------------------------------------------------ addresses
# Every address below is derived from a range's canonical name, or is a
# documentation address (RFC 5737) or a reserved name (RFC 6761): what is
# tested is which range a host sits in, never a real network.
import ipaddress  # noqa: E402

from multivac_rsi.redaction import (ADDRESS, ADDRESS_CLASS, PRIVATE, SiteAddresses,  # noqa: E402
                               machine_site_addresses, private_addresses, site_addresses)

PRIVATE_RANGES = {"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16"}


def test_the_hidden_ranges_are_exactly_the_private_shared_and_link_local_ones():
    assert {str(network) for network in redaction.PRIVATE_NETWORKS} == PRIVATE_RANGES


@pytest.mark.parametrize("network", sorted(PRIVATE_RANGES))
def test_an_address_inside_a_private_range_is_hidden_and_one_just_outside_is_not(network):
    net = ipaddress.ip_network(network)
    for inside in (net[1], net[-2]):
        tally = Counter()
        assert shown("ssh %s:22 true" % inside, secrets=(), tally=tally) == "ssh %s:22 true" % ADDRESS
        assert dict(tally) == {(ADDRESS_CLASS, PRIVATE): 1}
    for outside in (net[0] - 1, net[-1] + 1):
        text = "ping %s" % outside
        assert shown(text, secrets=()) == text


def test_what_only_looks_like_an_address_is_left_whole():
    first = ipaddress.ip_network("10.0.0.0/8")[1]
    for text in ("pip install pkg==%s.2" % first, "version 1.%s" % first, "loopback %s" % ipaddress.ip_address("127.0.0.1"),
                 "documentation %s" % ipaddress.ip_network("203.0.113.0/24")[7], "not one 999.%s" % "1.1.1",
                 "unspecified 0.0.0.0"):
        assert shown(text, secrets=()) == text, text
    # A sentence's full stop after an address is not part of it.
    assert private_addresses("reach %s." % first) == "reach %s." % ADDRESS


def test_an_address_a_name_rule_already_masked_is_not_counted_again():
    first = ipaddress.ip_network("10.0.0.0/8")[1]
    tally = Counter()
    assert shown("HTTPS_PROXY=http://%s:3128 go" % first, secrets=(), tally=tally) == "HTTPS_PROXY=[REDACTED] go"
    assert dict(tally) == {("proxy", "HTTPS_PROXY"): 1}


def test_a_cut_never_shows_part_of_a_private_address():
    address = str(ipaddress.ip_network("192.168.0.0/16")[-2])
    text = "x" * 30 + " dial tcp " + address + ":22: connection refused"
    for limit in range(0, len(text) + 2):
        kept = shown(text, secrets=(), limit=limit)
        assert "192.168" not in kept and "168.255" not in kept, (limit, kept)


SITE = {
    "control_host": "ctl.example.test",
    "egress_proxy": "http://198.51.100.7:3128",
    "runs_root": "/data/runs",
    "credential_files": ["credentials.env"],
    "operator_ssh": "someone@gw.example.test",
    "no_proxy": "localhost,203.0.113.20,.svc",
    "values": {
        "gateway_ip": "203.0.113.9",
        "agent_runner_image": "registry.example.test/ns/runner@sha256:" + "0" * 64,
        "report_name": "summary.html",
        "local_url": "http://localhost:8000",
        "metrics_url": "http://127.0.0.2:9000",
        "bind_addr": "0.0.0.0:8080",
        "dns_host": "x.test",
    },
}


def test_a_site_profile_names_its_addresses_and_only_those():
    found = site_addresses(SITE).replacements
    assert found == {
        "203.0.113.9": "{site:gateway_ip}",
        "registry.example.test": "{site:agent_runner_image:host}",
        "ctl.example.test": "{site:control_host}",
        "http://198.51.100.7:3128": "{site:egress_proxy}",
        "198.51.100.7": "{site:egress_proxy:host}",
        "someone@gw.example.test": "{site:operator_ssh}",
        "gw.example.test": "{site:operator_ssh:host}",
        # An item of a list is read on its own.
        "203.0.113.20": "{site:no_proxy}",
    }
    # A path, a file name in a field that names no address, and localhost are not a site's addresses.
    assert not set(found) & {"/data/runs", "credentials.env", "summary.html", "localhost", "http://localhost:8000",
                             "127.0.0.2", "0.0.0.0", "0.0.0.0:8080", "x.test"}


def test_a_site_address_is_shown_by_its_name_whole_words_only():
    site = site_addresses(SITE)
    tally = Counter()
    text = ("curl -x http://198.51.100.7:3128 https://ctl.example.test:8443/x ; ping 198.51.100.7 ; "
            "docker pull registry.example.test/ns/x ; ssh someone@gw.example.test ; "
            "HTTPS_PROXY=http://198.51.100.7:3128 ./go ; ctl.example.test.other ; myctl.example.test")
    assert shown(text, secrets=(), tally=tally, site=site) == (
        "curl -x {site:egress_proxy} https://{site:control_host}:8443/x ; ping {site:egress_proxy:host} ; "
        "docker pull {site:agent_runner_image:host}/ns/x ; ssh {site:operator_ssh} ; "
        "HTTPS_PROXY={site:egress_proxy} ./go ; ctl.example.test.other ; myctl.example.test")
    # A proxy slot holding only a site reference shows it: it is a name, not the value.
    assert dict(tally) == {(ADDRESS_CLASS, "site:egress_proxy"): 2, (ADDRESS_CLASS, "site:control_host"): 1,
                           (ADDRESS_CLASS, "site:egress_proxy:host"): 1,
                           (ADDRESS_CLASS, "site:agent_runner_image:host"): 1, (ADDRESS_CLASS, "site:operator_ssh"): 1}
    assert masks("HTTPS_PROXY", "{site:egress_proxy}") is None and masks("NO_PROXY", "{site:egress_proxy:host}:3128") is None
    # One with anything else in it is still a value.
    assert masks("HTTPS_PROXY", "http://user:pw@{site:egress_proxy:host}:3128") == "proxy"
    # And the structure's leaves get the same.
    assert shown_arguments({"cmd": "ping 198.51.100.7"}, secrets=(), site=site) == {"cmd": "ping {site:egress_proxy:host}"}


def test_a_cut_never_shows_part_of_a_site_address():
    site = site_addresses(SITE)
    text = "x" * 30 + " curl -x http://198.51.100.7:3128 done"
    for limit in range(0, len(text) + 2):
        kept = shown(text, secrets=(), limit=limit, site=site)
        assert "198.51" not in kept and "100.7" not in kept, (limit, kept)


def test_without_a_site_profile_only_the_private_ranges_are_hidden():
    text = "ping 198.51.100.7 ; ping %s" % ipaddress.ip_network("10.0.0.0/8")[1]
    assert shown(text, secrets=()) == "ping 198.51.100.7 ; ping %s" % ADDRESS
    assert shown(text, secrets=(), site=SiteAddresses({}, "none")) == shown(text, secrets=())


def test_this_machines_profile_is_read_and_its_absence_is_said(monkeypatch, tmp_path):
    from multivac_rsi import site_profile

    monkeypatch.setenv(site_profile.PROFILE_ENV, "")
    assert machine_site_addresses().state == "none on this machine"
    monkeypatch.setenv(site_profile.PROFILE_ENV, str(tmp_path / "gone.json"))
    missing = machine_site_addresses()
    assert missing.state == "profile missing" and not missing
    profile = tmp_path / "site.json"
    template = (site_profile.Path(__file__).resolve().parents[1] / "examples/sites/example.json").read_text()
    profile.write_text(template)
    monkeypatch.setenv(site_profile.PROFILE_ENV, str(profile))
    loaded = machine_site_addresses()
    assert loaded.state == "loaded" and loaded.replacements == site_addresses(site_profile.load_site(profile)).replacements
    # The console's command text reads it: an address the profile names is shown by its name.
    some = sorted(loaded.replacements)[0]
    assert loaded.replacements and command_text("ping " + some) == "ping " + loaded.replacements[some]
    profile.write_text("{not json")
    assert machine_site_addresses().state == "unreadable (JSONDecodeError)"
    # A profile the loader refuses (wrong schema) is unreadable too, and the console still shows what it can.
    profile.write_text('{"schema_version": "not-this-one"}')
    assert machine_site_addresses().state == "unreadable (ValueError)"
    near = str(ipaddress.ip_network("10.0.0.0/8")[1])
    assert command_text("ssh %s:22" % near) == "ssh %s:22" % ADDRESS


# A private key's PEM block. The markers are put together at run time so that
# no file in the repository holds one whole: a scanner that looks for them
# would otherwise stop at this test.
def marker(which, label):
    return "-----%s %s-----" % (which, label)


KEY_BODY = "q7Wv" * 16 + "\n" + "Zp3k" * 16 + "\n"


def key_block(label="RSA PRIVATE KEY", body=KEY_BODY):
    return marker("BEGIN", label) + "\n" + body + marker("END", label) + "\n"


def no_key_body_in(text):
    return not any(piece in text for piece in ("q7W", "7Wv", "Wvq", "vq7", "Zp3", "p3k", "3kZ", "kZp"))


@pytest.mark.parametrize("label", ["RSA PRIVATE KEY", "OPENSSH PRIVATE KEY", "EC PRIVATE KEY", "DSA PRIVATE KEY",
                                   "ENCRYPTED PRIVATE KEY", "PRIVATE KEY", "PGP PRIVATE KEY BLOCK"])
def test_a_private_key_block_is_hidden_whole_by_its_markers_and_counted_apart(label):
    tally = Counter()
    kept = shown("$ cat id\n" + key_block(label) + "$ ls\n", secrets=(), tally=tally)
    assert kept == "$ cat id\n" + marker("BEGIN", label) + "[REDACTED]" + marker("END", label) + "\n$ ls\n"
    assert dict(tally) == {(redaction.KEY_BLOCK_CLASS, label): 1}


@pytest.mark.parametrize("label", ["CERTIFICATE", "PUBLIC KEY", "RSA PUBLIC KEY", "CERTIFICATE REQUEST"])
def test_a_certificate_or_a_public_key_is_left_as_written(label):
    text = key_block(label)
    assert shown(text, secrets=()) == text
    # Also beside a private key, which takes the rule past its quick look.
    beside = shown(text + key_block("RSA PRIVATE KEY"), secrets=())
    assert beside.startswith(text) and no_key_body_in(beside[len(text):])


def test_what_follows_a_long_key_block_is_still_shown_under_a_limit():
    # The block is removed from the whole text before the cut, so its END line
    # and what comes after it fit in what is shown.
    text = "$ cat id\n" + key_block(body=KEY_BODY * 80) + "$ echo done\n"
    kept = shown(text, secrets=(), limit=200)
    assert no_key_body_in(kept) and kept.endswith("$ echo done\n")


def test_a_key_block_inside_escaped_json_and_two_blocks_apart_are_each_hidden():
    escaped = '{"key": "%s", "n": 1}' % key_block().replace("\n", "\\n")
    assert no_key_body_in(shown(escaped, secrets=())) and shown(escaped, secrets=()).endswith('\\n", "n": 1}')
    two = key_block("EC PRIVATE KEY") + "between the two\n" + key_block("OPENSSH PRIVATE KEY")
    kept = shown(two, secrets=())
    assert no_key_body_in(kept) and "between the two" in kept


def test_an_end_line_of_another_label_does_not_close_the_block():
    # Hidden to the end of the text: the safe side of a mismatch.
    text = marker("BEGIN", "RSA PRIVATE KEY") + "\n" + KEY_BODY + marker("END", "EC PRIVATE KEY") + "\nafter " + KEY_BODY
    assert no_key_body_in(shown(text, secrets=()))


def test_a_text_cut_anywhere_before_the_end_line_shows_none_of_the_key():
    # The text a reader kept may stop inside the block (an output longer than
    # is kept); a limit may fall inside it, or before its END line.
    text = "x" * 20 + " $ cat key\n" + key_block() + "done\n"
    for at in range(0, len(text) + 1):
        kept = shown(text[:at], secrets=())
        assert no_key_body_in(kept), (at, kept)
        limited = shown(text, secrets=(), limit=at)
        assert no_key_body_in(limited), (at, limited)


def test_an_end_line_no_begin_line_opened_hides_what_comes_before_it():
    # ``tail -n`` of a key file: the text starts inside the block.
    tail = "Zp3k" * 16 + "\n" + "q7Wv" * 16 + "\n" + marker("END", "OPENSSH PRIVATE KEY") + "\n"
    tally = Counter()
    kept = shown(tail + "$ ls\n", secrets=(), tally=tally)
    assert kept == "[REDACTED]" + marker("END", "OPENSSH PRIVATE KEY") + "\n$ ls\n"
    assert dict(tally) == {(redaction.KEY_BLOCK_CLASS, "OPENSSH PRIVATE KEY"): 1}
    # Shown again, it stays as it is and is not counted again.
    again = Counter()
    assert shown(kept, secrets=(), tally=again) == kept and not again


def test_an_end_line_after_a_whole_block_hides_back_only_to_that_block():
    text = (key_block("RSA PRIVATE KEY") + "between the two\n" + "q7Wv" * 16 + "\n"
            + marker("END", "EC PRIVATE KEY") + "\nafter\n")
    tally = Counter()
    kept = shown(text, secrets=(), tally=tally)
    assert no_key_body_in(kept) and "between the two" not in kept and kept.endswith("\nafter\n")
    assert kept.startswith(marker("BEGIN", "RSA PRIVATE KEY") + "[REDACTED]" + marker("END", "RSA PRIVATE KEY"))
    assert dict(tally) == {(redaction.KEY_BLOCK_CLASS, "RSA PRIVATE KEY"): 1,
                           (redaction.KEY_BLOCK_CLASS, "EC PRIVATE KEY"): 1}


@pytest.mark.parametrize("label", ["CERTIFICATE", "PUBLIC KEY", "RSA PUBLIC KEY"])
def test_an_end_line_of_a_certificate_or_public_key_hides_nothing(label):
    text = "q7Wv" * 16 + "\n" + marker("END", label) + "\n"
    assert shown(text, secrets=()) == text


def test_every_tail_of_a_key_block_shows_none_of_the_key():
    # The mirror of a text cut before the END line: every start inside the block.
    text = "$ cat key\n" + key_block() + "done\n"
    for at in range(0, len(text) + 1):
        kept = shown(text[at:], secrets=())
        assert no_key_body_in(kept), (at, kept)


# Credentials of a published shape. Each is put together at run time, like the
# PEM markers above, so that no file in the repository holds one whole; the
# body is a fixed pattern, so a test can say that none of it is left.
BODY = "Qx7mZ2kL" * 12


def body(n):
    return BODY[:n]


def no_body_in(text):
    return not any(piece in text for piece in ("Qx7m", "7mZ2", "Z2kL", "kLQx"))


SHAPED = [
    ("github", "gh" + "p_" + body(36)),
    ("github", "gh" + "s_" + body(36)),
    ("github", "github" + "_pat_" + body(22) + "_" + body(59)),
    ("aws", "AK" + "IA" + body(16).upper()),
    ("aws", "AS" + "IA" + body(16).upper()),
    ("sk", "sk" + "-proj-" + body(48)),
    ("sk", "sk" + "-ant-api03-" + body(40) + "-" + body(20)),
    ("sk", "sk" + "-" + body(48)),
    ("huggingface", "hf" + "_" + body(34)),
    ("slack", "xo" + "xb-1234567890-1234567890123-" + body(24)),
    ("google", "AI" + "za" + body(35)),
    ("gitlab", "gl" + "pat-" + body(20)),
    ("jwt", "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiJ4In0." + body(43)),
]


@pytest.mark.parametrize("kind,value", SHAPED)
def test_a_credential_of_a_published_shape_is_hidden_with_no_name_beside_it(kind, value):
    for text in ("%s\n", "| token | %s |", "The key in that file is %s.", "tool %s --verbose", "'%s'",
                 "echo %s", '{"t": "%s"}', "(%s)", "export X=%s"):
        tally = Counter()
        kept = shown(text % value, secrets=(), tally=tally)
        assert no_body_in(kept) and "[REDACTED]" in kept, kept
        assert dict(tally) == {(redaction.TOKEN_SHAPE_CLASS, kind): 1}, text
        # Nothing of the issuer's prefix is left beside the mark either.
        assert kept == (text % "[REDACTED]"), kept


#: Text near one of those shapes that is not a credential. Each must come back exactly as typed.
NEAR_A_SHAPE = [
    "task-specific", "a risk-averse policy", "pip install scikit-learn", "import sk-learn",
    "sk-" + "abcdefgh" * 5,                                # no digit
    "my-sk-" + body(40) + "1",                             # sk- touching a word
    "sk-" + body(12),                                      # too short (this file's own KEY is one)
    "hf_hub_download(repo_id='x')", "hf_" + "abcdefghij" * 4,   # a name; one case only
    "X" + "AKIA" + body(16).upper(), "AKIA" + body(15).upper(), "AKIA" + body(17).upper(), "the AKIA prefix",
    "eyJhIjoxfQ==", "ey" + "JhbGciOiJIUzI1NiJ9", "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiJ4In0.",
    "ghp_" + body(35), "ghp_" + body(37), "github_pat_" + body(20),
    "xoxb-short", "xox" + "b-" + body(12), "glpat-short", "AIza" + body(34), "AIza" + body(36),
]


@pytest.mark.parametrize("text", NEAR_A_SHAPE)
def test_text_near_a_published_shape_is_left_as_written(text):
    assert shown(text, secrets=()) == text


def test_a_shaped_credential_in_a_named_slot_is_masked_and_counted_once():
    tally = Counter()
    kept = shown("api_key=%s ./go" % SHAPED[0][1], secrets=(), tally=tally)
    assert kept == "api_key=[REDACTED] ./go"
    assert dict(tally) == {(redaction.TOKEN_SHAPE_CLASS, "github"): 1}


def test_a_shaped_credential_a_limit_cuts_through_shows_none_of_it():
    # Replaced on the whole text before the cut, like a key block.
    for kind, value in SHAPED:
        for at in range(0, len(value) + 2, 5):
            kept = shown("x" * 99 + " " + value + " after", secrets=(), limit=100 + at)
            assert no_body_in(kept), (kind, at, kept)


@pytest.mark.parametrize("text,name", [
    ("user.password=" + KEY, "user.password"),                       # git config -l
    ("spring.datasource.password = " + KEY, "spring.datasource.password"),
    ("remote.origin.TOKEN='%s'" % KEY, "remote.origin.TOKEN"),
    ("x.api-key=" + KEY, "x.api-key"),
    ("app.user=me, app.token=" + KEY, "app.token"),
])
def test_a_dotted_name_ending_in_a_credential_word_is_masked(text, name):
    tally = Counter()
    kept = shown(text, secrets=(), tally=tally)
    assert KEY not in kept and kept.endswith("[REDACTED]"), kept
    assert sum(tally.values()) == 1 and list(tally)[0][1] == name.upper()


@pytest.mark.parametrize("text,name", [
    # A middle item of a list: the value ends at a comma followed by a space.
    ("app.user=me, app.token=%s, app.host=h" % KEY, "app.token"),
    ("x, a.token=%s, y" % KEY, "a.token"),
    ("curl -d 'u=me, cfg.api_key=%s, scope=all'" % KEY, "cfg.api_key"),
    ("cfg: a.user=me, a.token=%s, a.host=h" % KEY, "a.token"),
])
def test_a_dotted_credential_in_the_middle_of_a_list_is_masked(text, name):
    tally = Counter()
    assert shown(text, secrets=(), tally=tally) == text.replace(KEY, "[REDACTED]")
    assert dict(tally) == {(redaction.CREDENTIAL, name.upper()): 1}


@pytest.mark.parametrize("text", [
    "app.user=me, app.token=abcdEFGH1234wxyz, app.host=h",
    "a, b.token=abcdEFGH1234wxyz",
    "first, cfg.password=abcdEFGH1234wxyz, last",            # reads as a tuple assignment, even to ast.parse
    "x, a.token=abcdEFGH1234wxyz, y",
    "connect failed, db.password=abcdEFGH1234wxyz, retrying",  # a log line of that shape
])
def test_a_secret_that_looks_like_a_variable_is_masked(text):
    assert shown(text, secrets=()) == text.replace("abcdEFGH1234wxyz", "[REDACTED]")


@pytest.mark.parametrize("text,want,name", [
    # Known over-masking: in a tuple assignment the variable after a dotted credential name is hidden and
    # tallied once. In text a tuple target and a ``name=secret`` item of a comma list are the same thing.
    ("        self.base_url, self.api_key = base_url, api_key",   # tests/test_ragas_evaluation.py
     "        self.base_url, self.api_key = [REDACTED], api_key", "self.api_key"),
    ("X=1; a.base_url, a.api_key = base_url, api_key", "X=1; a.base_url, a.api_key = [REDACTED], api_key", "a.api_key"),
])
def test_a_tuple_assignment_after_a_dotted_credential_name_is_masked_and_tallied(text, want, name):
    tally = Counter()
    assert shown(text, secrets=(), tally=tally) == want
    assert dict(tally) == {(redaction.CREDENTIAL, name.upper()): 1}


@pytest.mark.parametrize("text,want", [
    # A comma inside a bare value is part of it; only a comma followed by a space ends it.
    ("app.password=hunter,2secretvalue", "app.password=[REDACTED]"),
    ("app.token=abc,defghijklmno", "app.token=[REDACTED]"),
    ("app.user=me, app.token=abc,defghijklmno, app.host=h", "app.user=me, app.token=[REDACTED], app.host=h"),
])
def test_a_comma_without_a_space_stays_in_a_dotted_value(text, want):
    assert shown(text, secrets=()) == want


@pytest.mark.parametrize("text", [
    "exports.createScalarToken = createScalarToken", "app.db_password=" + KEY, "self.token=make_token(u)",
    "user.password=$PASS", "cfg.secret=abc", "a.password == b.password",
    "x.user, x.token = user, token",                             # a value too short to be a secret
])
def test_a_dotted_name_that_is_not_a_credential_slot_is_left_as_written(text):
    assert shown(text, secrets=()) == text


@pytest.mark.parametrize("text", [
    "machine example.invalid login me password " + KEY,
    "machine example.invalid\n  login me\n  password " + KEY + "\n",
    "default login anonymous password " + KEY,
    "machine example.invalid login me\npasswd " + KEY,
])
def test_a_netrc_password_is_masked(text):
    tally = Counter()
    kept = shown(text, secrets=(), tally=tally)
    assert KEY not in kept and "[REDACTED]" in kept, kept
    assert dict(tally) == {(redaction.CREDENTIAL, "NETRC_PASSWORD"): 1}


@pytest.mark.parametrize("text", [
    "the password reset link", "Password protected archive", "a password manager", "  password $NETRC_PASS",
    "check the login form and password field", "login me password", "password",
    "password rotation is due next month", "password reset links expire after one hour",
    "  password policy requires twelve characters", "machine learning notes\npassword rotation is due next month",
])
def test_password_as_a_word_in_prose_is_left_as_written(text):
    assert shown(text, secrets=()) == text


@pytest.mark.parametrize("text,name", [
    ("data:\n  api_key: " + KEY + "\n", "API_KEY"),             # kubectl get secret -o yaml
    ("- token: " + KEY, "TOKEN"),
    ("password: '%s'  # rotated\n" % KEY, "PASSWORD"),
    ("auth:\n    client_secret: \"%s\"\n" % KEY, "CLIENT_SECRET"),
])
def test_a_yaml_field_named_as_a_credential_is_masked(text, name):
    tally = Counter()
    kept = shown(text, secrets=(), tally=tally)
    # Only the value goes; its quotes, the comment and the line around it stay.
    assert kept == text.replace(KEY, "[REDACTED]"), kept
    assert dict(tally) == {(redaction.CREDENTIAL, name): 1}


@pytest.mark.parametrize("text", [
    "echo token: " + KEY,                        # not at the start of its line
    "token: " + KEY + " was rotated yesterday",  # not the whole rest of its line
])
def test_a_yaml_field_is_a_whole_line_and_nothing_less(text):
    # A name and a colon in the middle of a line, or followed by more words,
    # is prose or a command, not a field; only the value rule sees it.
    assert shown(text, secrets=()) == text
    assert KEY not in shown(text, secrets=(KEY,))


@pytest.mark.parametrize("text", [
    "key: value_of_thing", "  Key: the_main_idea", "the key: insight", "token: the thing we need",
    "max_tokens: 4096", "password: $DB_PASS", "secret_key_base: <%= ENV['X'] %>", "api_key:",
    "sort_keys: true", "token_count: 123456",
])
def test_a_yaml_looking_line_that_is_not_a_credential_slot_is_left_as_written(text):
    assert shown(text, secrets=()) == text
