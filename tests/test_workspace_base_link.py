"""Seeding a generation's base weights without a second copy of them.

The chain example seeds the base model into the Agent workspace so the Agent
can look at the weights it is iterating. That seed was a full copy: in run
v02lora-chain-20261117d each generation's `self/base/model-00000-of-00001.safetensors`
was 5.03 GB with a link count of 1, and the same seed on the 27B base would be
about 52 GB per generation on a shared volume.

Hard links remove those bytes, and they also share the inode -- in this
deployment one base blob in the artifact store carries 55 links, across runs --
so a write through the link would reach every other reference. That is the
whole reason the default is still a copy, and why linking is refused unless
the asset is read-only for everyone.
"""
from pathlib import Path

import pytest

from multivac_rsi.serve import copy_model_tree, link_model_tree
from test_configured_task_setup import plugin  # noqa: F401  (a fixture)
from test_deploy_handover import _host


def model(root, *, read_only=True):
    root.mkdir(parents=True)
    (root / 'config.json').write_text('{"arch":"minicpm"}\n', encoding='utf-8')
    (root / 'model-00000-of-00001.safetensors').write_bytes(b'fake-weights' * 64)
    nested = root / 'nested'
    nested.mkdir()
    (nested / 'tokenizer.json').write_text('{}', encoding='utf-8')
    if read_only:
        for path in root.rglob('*'):
            if path.is_file():
                path.chmod(0o444)
    return root


def test_a_linked_tree_adds_no_bytes(tmp_path):
    source = model(tmp_path / 'assets')
    destination = link_model_tree(source, tmp_path / 'self/base')

    for relative in ('config.json', 'model-00000-of-00001.safetensors', 'nested/tokenizer.json'):
        linked, original = destination / relative, source / relative
        assert linked.stat().st_ino == original.stat().st_ino, relative
        assert linked.stat().st_nlink == 2, relative
        assert linked.read_bytes() == original.read_bytes()
    # The tree is readable exactly as a copy would be, and is not a symlink
    # farm: the platform refuses links in inputs, and these are not links.
    assert not any(path.is_symlink() for path in destination.rglob('*'))


def test_a_writable_asset_is_refused_by_name(tmp_path):
    """The deployment makes its asset read-only; the platform does not do it."""
    source = model(tmp_path / 'assets', read_only=False)
    with pytest.raises(ValueError, match='writable'):
        link_model_tree(source, tmp_path / 'self/base')
    # And it says which file, because that is the actionable part.
    try:
        link_model_tree(source, tmp_path / 'self/base2')
    except ValueError as error:
        assert 'config.json' in str(error) or 'safetensors' in str(error)
    # One writable file among read-only ones is still a refusal.
    mostly = model(tmp_path / 'mostly')
    (mostly / 'config.json').chmod(0o644)
    with pytest.raises(ValueError, match='config.json'):
        link_model_tree(mostly, tmp_path / 'self/base3')


def test_a_source_holding_links_is_refused(tmp_path):
    """A Hugging Face snapshot is a symlink farm; linking one would hide that."""
    source = model(tmp_path / 'assets')
    (source / 'extra.json').symlink_to(source / 'config.json')
    with pytest.raises(ValueError, match='cannot hold links'):
        link_model_tree(source, tmp_path / 'self/base')


def test_the_host_materializes_a_generation_either_way(tmp_path):
    source = model(tmp_path / 'assets')
    mount = tmp_path / 'mount_space'
    mount.mkdir()
    host = _host(tmp_path)
    try:
        host.register_generation('gen-link')
        linked = host.copy_base_model_into('gen-link', source=source, mount_root=mount,
                                           materialize='link')
        assert (linked / 'model-00000-of-00001.safetensors').stat().st_nlink == 2
        assert host.generations.get('gen-link').weight_dir == str(linked)

        host.register_generation('gen-copy')
        copied = host.copy_base_model_into('gen-copy', source=source, mount_root=mount)
        assert (copied / 'model-00000-of-00001.safetensors').stat().st_nlink == 1, 'copy is the default'

        host.register_generation('gen-other')
        with pytest.raises(ValueError, match='copy or link'):
            host.copy_base_model_into('gen-other', source=source, mount_root=mount,
                                      materialize='reflink')
    finally:
        host.close()


def test_a_linked_tree_has_the_same_identity_as_a_copy(tmp_path):
    """``verify: training_model`` digests the seeded tree, so it must agree."""
    from multivac_rsi.artifacts import path_identity

    source = model(tmp_path / 'assets')
    linked = link_model_tree(source, tmp_path / 'linked')
    copied = copy_model_tree(source, tmp_path / 'copied')
    assert path_identity(linked)['sha256'] == path_identity(copied)['sha256']
    assert path_identity(linked)['sha256'] == path_identity(source)['sha256']


@pytest.mark.parametrize('seed, message', [
    ({'from': 'source:upstream/datasets', 'to': 'self/base', 'generation': 'base',
      'materialize': 'reflink'}, 'copy or link'),
    ({'from': 'source:upstream/datasets', 'to': 'requests',
      'materialize': 'link'}, 'generation seed'),
])
def test_a_configuration_cannot_ask_for_an_unusable_materialization(tmp_path, plugin, seed,
                                                                    message):
    """Refused while reading the configuration, before any plugin is loaded."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from test_configured_task_setup import _options

    options = _options(tmp_path)
    options['workspace']['seed'].append(seed)
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**options)
    assert plugin == []
