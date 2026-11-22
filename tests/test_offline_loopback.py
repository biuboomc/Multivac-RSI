import sys
from types import SimpleNamespace

import pytest

from multivac_rsi.compute import process_boundary


def test_offline_namespace_enables_loopback_before_launch(monkeypatch):
    operations = []
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(
        unshare=lambda flags: operations.append(("namespace", flags)) or 0))
    monkeypatch.setattr(process_boundary, "_enable_loopback", lambda: operations.append(("loopback", True)), raising=False)
    process_boundary._enter_network_namespace("none", loopback=True)
    assert operations == [("namespace", 0x40000000), ("loopback", True)]


def test_open_network_does_not_mutate_namespace_or_interfaces(monkeypatch):
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", lambda *a, **k: pytest.fail("open mode must not create a namespace"))
    monkeypatch.setattr(process_boundary, "_enable_loopback", lambda: pytest.fail("open mode must not change interfaces"), raising=False)
    process_boundary._enter_network_namespace("open")


def test_loopback_failure_prevents_offline_launch(monkeypatch):
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(unshare=lambda flags: 0))
    def fail():
        raise process_boundary.ProcessBoundaryError("cannot enable isolated loopback")
    monkeypatch.setattr(process_boundary, "_enable_loopback", fail, raising=False)
    with pytest.raises(process_boundary.ProcessBoundaryError, match="loopback"):
        process_boundary._enter_network_namespace("none", loopback=True)


def test_loopback_is_explicit_and_boolean(monkeypatch):
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(unshare=lambda flags: 0))
    monkeypatch.setattr(process_boundary, "_enable_loopback", lambda: pytest.fail("unrequested loopback setup"))
    process_boundary._enter_network_namespace("none")
    with pytest.raises(process_boundary.ProcessBoundaryError, match="boolean"):
        process_boundary._enter_network_namespace("none", loopback="true")
