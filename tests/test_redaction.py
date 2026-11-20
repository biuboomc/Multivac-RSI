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


def test_redacting_twice_changes_nothing_more():
    text = ("HTTPS_PROXY=http://10.0.0.1:1 curl -H 'Authorization: Bearer abcdefgh' "
            "https://u:abcdefgh@h/ --api-key abcdefgh -d '{\"token\": \"abcdefgh\"}'")
    once = shown(text, secrets=())
    assert shown(once, secrets=()) == once and "abcdefgh" not in once
