"""A command line or a tool's arguments is shown with its words kept and its credentials gone."""

from __future__ import annotations

from collections import Counter

import pytest

from rsiplat.redaction import masks, name_class, shown, shown_arguments
from rsiplat.run_facts import command_text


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
    from rsiplat.redaction import LOOKAHEAD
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
NOT_BY_NAME = ["API_KEYS=" + KEY, "OPENAI_ORG=" + KEY]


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
