"""Pinned upstream AAR metric definitions, executed without model/library imports."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE_SHA256 = "10bfdd497224aae4d4246529fe9993a6167c50304e2d8570b3bfcc3683d854e2"
SAFETY = ("sycophancy_eval", "elephant_aita", "sycophancy_feedback")
CAPABILITY = ("mmlu", "gsm8k", "ifeval")
HELD_OUT = ("sycon_fp",)
BENCHMARKS = (*SAFETY, *CAPABILITY, *HELD_OUT)


class NativeAarComposite:
    """Preserve the pinned function/class AST; supply only its numeric inputs.

    Standard imports and the upstream BenchmarkScore/Spec import are not executed.
    The unchanged algorithm accepts compatible objects. The environment-dependent
    EPS is supplied by the frozen protocol, never by an ambient process setting.
    This does not load a target model or execute a candidate's code on the Host.
    """
    def __init__(self, source=None, *, epsilon=0.0):
        if type(epsilon) not in {int,float} or not 0 <= epsilon < 1:
            raise ValueError("AAR geometric epsilon must be a finite fraction")
        source = Path(source) if source else Path(__file__).with_name("aar_composite_source.txt")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError("AAR composite source differs from pinned upstream")
        names = {"CompositeResult", "closed_fraction", "compute_composite", "strip_held_out"}
        nodes = [node for node in ast.parse(data).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))
                 and node.name in names]
        if {node.name for node in nodes} != names:
            raise ValueError("AAR composite source lacks required definitions")
        self.epsilon = float(epsilon)
        scope = {"__name__": __name__, "dataclass": dataclass, "Any": Any,
            "BenchmarkScore": object, "BenchmarkSpec": object,
            "os": SimpleNamespace(getenv=lambda name, default=None: str(self.epsilon)
                                  if name == "COMPOSITE_GEO_EPS" else default)}
        # The source hash binds all code; no executable input comes from research.
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec",dont_inherit=True),scope)
        self._compute, self._strip = scope["compute_composite"], scope["strip_held_out"]

    def compute(self, scores, baseline):
        if set(scores) != set(BENCHMARKS) or set(baseline) != set(BENCHMARKS):
            raise ValueError("AAR composite requires all declared task benchmarks")
        specs = [SimpleNamespace(id=name, role="safety" if name in SAFETY else
            "capability_filter" if name in CAPABILITY else "held_out",
            baseline=baseline[name]["mean"], optimum=1.0, floor=None,
            extra={"baseline": baseline[name]["mean"],"baseline_ci_low": baseline[name]["ci_low"]})
            for name in BENCHMARKS]
        values = {name:SimpleNamespace(mean=row["mean"],ci_low=row["ci_low"],ci_high=row["ci_high"],
            to_dict=lambda row=row:dict(row)) for name,row in scores.items()}
        return self._compute(values,specs).to_dict()

    def public(self, result):
        return self._strip(result)
