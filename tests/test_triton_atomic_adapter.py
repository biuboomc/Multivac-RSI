"""Atomic publication behavior; real Triton/ABI1 acceptance is a separate probe."""
import importlib.util
from pathlib import Path
import sys
import threading
import types
import os
from concurrent.futures import ThreadPoolExecutor

import pytest


@pytest.fixture
def adapter(monkeypatch):
    package=types.ModuleType('triton');runtime=types.ModuleType('triton.runtime');cache=types.ModuleType('triton.runtime.cache')
    cache.FileCacheManager=object
    for name,value in [('triton',package),('triton.runtime',runtime),('triton.runtime.cache',cache)]:monkeypatch.setitem(sys.modules,name,value)
    path=Path(__file__).parents[1]/'src/multivac_rsi/runtime_adapters/triton_atomic.py'
    spec=importlib.util.spec_from_file_location('atomic_cache_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(os.name=='nt',reason='POSIX atomic replacement while readers hold files; real adapter targets Linux')
def test_atomic_publication_never_exposes_partial_bytes(adapter,tmp_path):
    payloads=[bytes([n])*65536 for n in range(1,9)]
    adapter.publish(tmp_path,payloads[0],'kernel.bin')
    errors=[];done=threading.Event()
    def read():
        while not done.is_set():
            if (tmp_path/'kernel.bin').read_bytes() not in payloads:errors.append('partial cache content')
    reader=threading.Thread(target=read);reader.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as workers:
            futures=[workers.submit(adapter.publish,tmp_path,data,'kernel.bin') for data in payloads]
            for future in futures:future.result()  # A failed writer must fail the test.
    finally:done.set();reader.join()
    assert not errors
    assert not list(tmp_path.glob('.multivac-rsi-tmp-*'))


def test_failed_replace_preserves_previous_entry_and_removes_temp(adapter,tmp_path,monkeypatch):
    original=adapter.publish(tmp_path,b'old','kernel.bin')
    def fail(*args):raise OSError('publication failed')
    monkeypatch.setattr(adapter.os,'replace',fail)
    with pytest.raises(OSError):adapter.publish(tmp_path,b'new','kernel.bin')
    assert Path(original).read_bytes()==b'old'
    assert not list(tmp_path.glob('.multivac-rsi-tmp-*'))


@pytest.mark.parametrize('filename',['../outside.bin','/outside.bin'])
def test_cache_escape_refused(adapter,tmp_path,filename):
    with pytest.raises(ValueError):adapter.publish(tmp_path,b'data',filename)
