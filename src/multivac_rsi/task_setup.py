"""Trusted startup plugins. Research turns are outside this lifecycle.

Plugins are trusted Host code the run configuration selects explicitly: an
installed entry point, an importable attribute, or a file the task package
carries (:mod:`multivac_rsi.plugin_reference`). A setup that resolves a further
selection of its own against the package declares ``bind_package_root(root)``,
which the run calls once, before any other hook.
They may transform a package before authority freeze, stage public assets,
and bind a fixed evaluator after worker allocation. They must not launch
research turns, score eagerly, or choose the Agent's next experiment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class TaskSetup(Protocol):
    # A worker-ready evaluator needs a freshly allocated physical environment.
    evaluation_binding: str

    def prepare_package(self, package): ...
    def prepare_agent(self, host, package) -> Path: ...
    def bind_worker(self, host, package, compute, lease) -> None: ...
    def finalize(self, host, package, report) -> dict: ...
    def close(self, host) -> None: ...


class DefaultTaskSetup:
    evaluation_binding = "startup"
    finalization_phases = ()

    def prepare_package(self, package):
        return package

    def prepare_agent(self, host, package):
        return host.workspace

    def restore_agent(self,host,package):
        if not host.resumed:raise ValueError('workspace restore requires resumed Host')
        return host.workspace

    def restore_worker(self,host,package,compute,lease):
        if self.evaluation_binding!='startup':
            raise ValueError('worker-ready task must implement its own restoration binding')

    def bind_worker(self, host, package, compute, lease):
        pass

    def close(self, host):
        pass

    def finalize(self, host, package, report):
        return {"ok": True}


def validate_setup(setup):
    if getattr(setup, "evaluation_binding", None) not in {"startup", "worker_ready"}:
        raise ValueError("task setup must declare startup or worker_ready evaluation binding")
    for method in ("prepare_package", "prepare_agent", "bind_worker", "close"):
        if not callable(getattr(setup, method, None)):
            raise TypeError("task setup is missing " + method)
    if hasattr(setup, "finalize") and not callable(setup.finalize):
        raise TypeError("task setup finalize must be callable")
    if hasattr(setup, "configure_compute") and not callable(setup.configure_compute):
        raise TypeError("task setup configure_compute must be callable")
    for method in ("restore_package", "restore_agent", "restore_worker", "bind_package_root"):
        if hasattr(setup, method) and not callable(getattr(setup, method)):
            raise TypeError("task setup " + method + " must be callable")
    required=getattr(setup,'required_research_services',())
    if (not isinstance(required,(list,tuple)) or any(not isinstance(name,str) or name not in {'training','inference'} for name in required)
        or len(set(required))!=len(required)):
        raise ValueError('required_research_services must declare distinct training/inference services')
    if hasattr(setup,'validate_research_configuration') and not callable(setup.validate_research_configuration):
        raise TypeError('task setup validate_research_configuration must be callable')
    return setup


def validate_research_bindings(setup,configuration):
    for name in getattr(setup,'required_research_services',()):
        if not getattr(configuration,name):raise ValueError('task setup requires configured '+name)
    validator=getattr(setup,'validate_research_configuration',None)
    if validator is not None:validator(configuration)
