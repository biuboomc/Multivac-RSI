"""Pinned plugin imports stay isolated from the current shared Kernel."""
import hashlib
import importlib
import sys
from types import ModuleType

import pytest

from rsiplat.plugin_snapshot import load_plugin_snapshot


def test_isolated_snapshot_rebinds_eager_and_deferred_plugin_imports(tmp_path,monkeypatch):
    parent=ModuleType('snapshot_fixture');parent.__path__=[]
    active=ModuleType('snapshot_fixture.rules');active.VALUE='new'
    monkeypatch.setitem(sys.modules,'snapshot_fixture',parent)
    monkeypatch.setitem(sys.modules,'snapshot_fixture.rules',active)
    sources={'rules':"VALUE='original'\n",'adapter':
        "from snapshot_fixture.rules import VALUE\n"
        "from rsiplat.budget import Budget\n"
        "def later():\n    from snapshot_fixture.rules import VALUE\n    return VALUE\n"}
    hashes={}
    for name,source in sources.items():
        data=source.encode();(tmp_path/(name+'.py')).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    modules=load_plugin_snapshot(tmp_path,public_package='snapshot_fixture',expected_hashes=hashes,entry_modules=['adapter'])
    assert modules['adapter'].VALUE=='original' and modules['adapter'].later()=='original'
    assert modules['adapter'].Budget is importlib.import_module('rsiplat.budget').Budget
    assert sys.modules['snapshot_fixture.rules'] is active and active.VALUE=='new'
    assert load_plugin_snapshot(tmp_path,public_package='snapshot_fixture',expected_hashes=hashes,entry_modules=['adapter'])['adapter'] is modules['adapter']
    (tmp_path/'rules.py').write_text("VALUE='tampered'\n")
    with pytest.raises(ValueError,match='content differs'):
        load_plugin_snapshot(tmp_path,public_package='snapshot_fixture',expected_hashes=hashes)


def test_all_declared_source_hashes_checked_before_any_plugin_exec(tmp_path):
    marker=tmp_path/'executed'
    source="from pathlib import Path\nPath("+repr(str(marker))+").write_text('executed')\n"
    (tmp_path/'adapter.py').write_text(source)
    (tmp_path/'unused.py').write_text('changed')
    with pytest.raises(ValueError,match='content differs'):
        load_plugin_snapshot(tmp_path,public_package='some_plugin',
            expected_hashes={'adapter':hashlib.sha256(source.encode()).hexdigest(),'unused':'0'*64},entry_modules=['adapter'])
    assert not marker.exists()
