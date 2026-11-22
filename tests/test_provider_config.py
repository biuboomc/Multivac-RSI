"""The declared gateway configuration: what it renders and what it refuses."""
import pytest

from multivac_rsi.runner.provider_config import (
    OMIT, Computed, CredentialRef, Setting, Table, document, resolve, unconfigured,
)

SETTINGS = {"base_url": "http://gateway.test/v1", "model": "newapi/m1",
            "provider": "newapi", "api_key": "a-key-no-document-carries"}


def test_an_absent_value_leaves_its_key_out_rather_than_writing_an_empty_one():
    """A CLI reading ``base_url = ""`` does not fall back to its own default."""
    body = {"here": Setting("model"), "gone": Setting("nothing_declares_this")}
    assert resolve(body, SETTINGS) == {"here": "newapi/m1"}


def test_an_absent_value_drops_the_list_entry_it_was_rather_than_leaving_a_hole():
    assert resolve([Setting("model"), Setting("absent"), "tail"], SETTINGS) == ["newapi/m1", "tail"]


def test_a_setting_can_be_shaped_for_a_cli_that_wants_it_another_way():
    """OpenCode names a bare model where the run config may carry provider/model."""
    bare = Setting("model", via=lambda value: value.split("/", 1)[1])
    assert resolve({"id": bare}, SETTINGS) == {"id": "m1"}


def test_a_document_key_can_come_from_a_setting():
    """Three of the five CLIs key their provider block by the provider's name."""
    assert resolve({Setting("provider"): {"ok": True}}, SETTINGS) == {"newapi": {"ok": True}}


def test_a_key_that_renders_to_nothing_takes_its_whole_entry_with_it():
    assert resolve({Setting("absent"): {"ok": True}, "kept": 1}, SETTINGS) == {"kept": 1}


def test_a_key_that_renders_to_something_other_than_a_name_is_refused():
    with pytest.raises(ValueError, match="render to a name"):
        resolve({Computed(lambda values: 7): "x"}, SETTINGS)


@pytest.mark.parametrize("style, expected", [
    ("name", "OPENAI_API_KEY"),
    ("braced", "{env:OPENAI_API_KEY}"),
    ("dollar", "$OPENAI_API_KEY"),
])
def test_a_credential_is_referenced_by_variable_in_each_clis_own_syntax(style, expected):
    """The key itself must never reach a document.

    The worker's workspace and its artifacts are collected after a run, so a
    credential written into a configuration file there would be collected with
    them. Every CLI reads the variable instead, and spells the reference its
    own way.
    """
    rendered = resolve({"apiKey": CredentialRef(style)}, SETTINGS,
                       credential_variable="OPENAI_API_KEY")
    assert rendered == {"apiKey": expected}
    assert SETTINGS["api_key"] not in str(rendered)


def test_a_credential_reference_with_no_declared_variable_is_refused():
    with pytest.raises(ValueError, match="declared api_key variable"):
        resolve(CredentialRef("name"), SETTINGS)


def test_a_declared_document_carries_no_setting_value_it_was_not_given():
    rendered = document("json", {"url": Setting("base_url")}, SETTINGS).render()
    assert '"url": "http://gateway.test/v1"' in rendered
    assert SETTINGS["api_key"] not in rendered


def test_toml_keeps_the_declared_order_so_top_level_keys_precede_every_table():
    """TOML reads a key after a table header as a key *of* that table.

    Codex's profile has both, so the order is not cosmetic: emitting
    ``model_auto_compact_token_limit`` after ``[model_providers.newapi]`` would
    silently make it a provider field and leave the real setting unset.
    """
    body = (
        Table("", {"model": Setting("model"), "limit": 100}),
        Table(Computed(lambda values: "model_providers." + values["provider"]),
              {"base_url": Setting("base_url"), "env_key": CredentialRef("name")}),
        Table("features", {"browser_use": False}),
    )
    text = document("toml", body, SETTINGS, credential_variable="OPENAI_API_KEY").render()
    assert text.splitlines()[:2] == ['model = "newapi/m1"', "limit = 100"]
    assert text.index("limit = 100") < text.index("[model_providers.newapi]")
    try:
        import tomllib
    except ImportError:
        tomllib = pytest.importorskip("tomli", reason="no TOML reader on this interpreter")
    parsed = tomllib.loads(text)
    assert parsed["limit"] == 100 and parsed["model"] == "newapi/m1"
    assert parsed["model_providers"]["newapi"] == {
        "base_url": "http://gateway.test/v1", "env_key": "OPENAI_API_KEY"}
    assert parsed["features"] == {"browser_use": False}


def test_a_toml_entry_refuses_a_value_no_cli_could_read():
    with pytest.raises(ValueError, match="TOML entry"):
        document("toml", (Table("t", {"nested": {"a": 1}}),), SETTINGS).render()


def test_a_table_whose_name_is_absent_is_left_out_whole():
    body = (Table("", {"kept": 1}), Table(Setting("absent"), {"dropped": 2}))
    text = document("toml", body, SETTINGS).render()
    assert "kept = 1" in text and "dropped" not in text


def test_an_unknown_format_is_refused_rather_than_written_as_text():
    with pytest.raises(ValueError, match="unknown gateway configuration format"):
        document("yaml", {}, SETTINGS).render()


def test_the_unconfigured_message_names_the_engine_the_setting_and_its_variables():
    """One wording for every harness; before this each engine had its own, and
    two had none at all."""
    message = unconfigured("opencode", "model",
                           {"model": ("RSI_OPENCODE_MODEL", "OPENAI_MODEL")})
    assert message == ("opencode has no gateway model: set RSI_OPENCODE_MODEL or OPENAI_MODEL, "
                       "or select one in the run config's agent driver")


def test_the_unconfigured_message_still_reads_when_nothing_declares_the_setting():
    assert "declare where it comes from" in unconfigured("pi", "model", {})


def test_omit_is_a_value_a_declaration_can_use_directly():
    """Codex's model catalog is a path when one exists and nothing otherwise."""
    assert resolve({"catalog": OMIT, "kept": 1}, SETTINGS) == {"kept": 1}
