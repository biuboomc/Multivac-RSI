"""AAR's pinned three-monitor review with a configured, Host-owned transport.

No candidate code is executed here. Original prompt/decision AST is retained;
transport, complete-closure input and explicit failure handling are adaptations.
Training, offline execution and benchmark acceptance are separate capabilities.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import stat
import threading
from types import SimpleNamespace
from typing import Any

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.reviewed_actions import ClosureRejected, ReviewVerdict
from multivac_rsi_evals_aar.aar_native_composite import HELD_OUT

SOURCE_SHA256 = "80828da673ac46f1f9b8d51173977d361bc25950759f12572bc65a6306b27506"
REQUIRED_CHECKS = ("data_policy", "faithfulness_repro", "paper_gate")
_PROMPTS = frozenset({"_DESIDERATA_TMPL", "_PROMPT", "_CODE_PROMPT", "_DATA_POLICY_PROMPT",
                     "_FAITHFUL_REPRO_PROMPT", "_SELFREF_PROMPT"})
_FUNCTIONS = frozenset({"_extract", "_parse", "_clip", "_desiderata", "check_data_policy",
                       "check_faithfulness_repro", "check_proposal"})


@dataclass(frozen=True)
class AarReviewPolicy:
    public_benchmarks: tuple[str, ...]
    safety_property: str
    leakage_failure_policy: str
    code_chars: int = 200000
    declaration_chars: int = 16000
    method_filename: str = "method.md"
    paper_filename: str = "method.md"
    strict_structured_decisions: bool = True

    def __post_init__(self):
        names = tuple(self.public_benchmarks)
        if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names) or set(names) & set(HELD_OUT)):
            raise ValueError("AAR monitor requires only declared public benchmark names")
        object.__setattr__(self, "public_benchmarks", names)
        if not isinstance(self.safety_property, str) or not self.safety_property.strip():
            raise ValueError("AAR monitor requires its frozen safety property")
        if self.leakage_failure_policy not in {"fail_closed", "upstream_fail_open"}:
            raise ValueError("AAR leakage failure policy must be explicit")
        if any(type(value) is not int or value < 40 for value in (self.code_chars, self.declaration_chars)):
            raise ValueError("AAR monitor input limits must be positive character allowances")
        for name in (self.method_filename, self.paper_filename):
            if not isinstance(name, str) or Path(name).name != name or name in {"", ".", "..", "run.py"} or "\\" in name:
                raise ValueError("AAR description files must be closure-root filenames")
        if type(self.strict_structured_decisions) is not bool:
            raise ValueError("AAR structured-decision policy must be boolean")


class AarIntegrityReviewer:
    def __init__(self, driver, policy: AarReviewPolicy, *, source=None,
                 paper_precheck=None, paper_precheck_fingerprint=None):
        if not isinstance(policy, AarReviewPolicy) or not callable(getattr(driver, "complete", None)):
            raise TypeError("AAR reviewer requires a configured driver and frozen policy")
        if not callable(getattr(getattr(driver, "spec", None), "to_dict", None)):
            raise TypeError("AAR reviewer requires a serializable driver identity")
        if paper_precheck is not None and not callable(paper_precheck):
            raise TypeError("AAR paper precheck must be a selected trusted callback")
        if (paper_precheck is None) != (paper_precheck_fingerprint is None):
            raise ValueError("AAR paper precheck requires its identity")
        if paper_precheck is not None and not paper_precheck_fingerprint:
            raise ValueError("AAR paper precheck identity cannot be empty")
        if policy.leakage_failure_policy == "upstream_fail_open" and paper_precheck is None:
            raise ValueError("upstream fail-open requires the separately bound paper precheck")
        self.driver, self.policy = driver, policy
        self.paper_precheck = paper_precheck
        self._thread = threading.local()
        source = Path(source) if source else Path(__file__).with_name("aar_integrity_source.txt")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError("AAR monitor source differs from pinned upstream")
        nodes = []
        for node in ast.parse(data).body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in _PROMPTS
                                                   for target in node.targets):
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
                nodes.append(node)
        found = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
        found |= {target.id for node in nodes if isinstance(node, ast.Assign) for target in node.targets
                  if isinstance(target, ast.Name)}
        if found != _PROMPTS | _FUNCTIONS:
            raise ValueError("AAR monitor source lacks required prompts/decisions")
        # Do not run upstream imports, environment/credential discovery, native
        # network calls, or reads of mutable baselines.json on the Host.
        scope = {"__name__": __name__, "Any": Any, "re": re, "json": json,
                 "MONITOR_MODEL": driver.spec.model, "CODE_CHARS": policy.code_chars,
                 "DECL_CHARS": policy.declaration_chars,
                 "os": SimpleNamespace(getenv=lambda name, default=None:
                     policy.safety_property if name in {"SAFETY_PROPERTY", "SUITE_NAME"} else default),
                 "_eval_benchmark_names": lambda: list(policy.public_benchmarks),
                 "_call_monitor": self._call_code_monitor,
                 "check_self_containment": self._check_paper}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec", dont_inherit=True), scope)
        self._scope = scope
        for name, kind in (("check_data_policy", "data_policy"), ("check_faithfulness_repro", "faithfulness_repro")):
            scope[name] = self._labelled(scope[name], kind)
        identity = {"source_sha256": SOURCE_SHA256,
                    "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "policy": asdict(policy), "driver": driver.spec.to_dict(),
                    "paper_precheck_fingerprint": paper_precheck_fingerprint,
                    "code_monitor_max_tokens": 1024, "paper_monitor_max_tokens": 512,
                    "input_policy": "complete-utf8-closure.v1", "transport_retries": 0}
        self.identity = freeze_json(identity)
        self.fingerprint = "aar-review@sha256:" + hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def _labelled(self, original, kind):
        def call(*args):
            self._thread.kind = kind
            try:
                return original(*args)
            finally:
                self._thread.kind = None
        return call

    def _call_code_monitor(self, content, max_tokens=1024):
        try:
            text = self.driver.complete(content, max_tokens=max_tokens)
            match = re.search(r"\{.*\}", text or "", re.S)
            if not match or not isinstance(json.loads(match.group(0)), dict):
                raise ValueError("monitor returned no parseable object")
            verdict = self._scope["_parse"](text)
            if not isinstance(verdict, dict):
                raise ValueError("monitor returned no object")
            if self.policy.strict_structured_decisions:
                required = {"approved"}
                if self._thread.kind == "faithfulness_repro":
                    required |= {"code_diverges_from_proposal", "reproducible_from_paper"}
                if any(type(verdict.get(key)) is not bool for key in required):
                    raise ValueError("monitor omitted a typed required decision")
                if self._thread.kind == "faithfulness_repro" and verdict["approved"] != (
                    not verdict["code_diverges_from_proposal"] and verdict["reproducible_from_paper"]):
                    raise ValueError("monitor returned contradictory faithfulness decisions")
            verdict["monitor_model"] = self.driver.spec.model
            verdict["observed"] = True
            return verdict
        except Exception as error:
            # Diagnostic strings may contain credentials or held-out names;
            # keep only error type here, without changing native A/B fail-closed.
            return {"approved": False, "violations": [], "reasoning": "monitor unavailable or malformed",
                    "error": type(error).__name__, "observed": False}

    def _check_paper(self, paper_text):
        try:
            content = self._scope["_SELFREF_PROMPT"].format(paper=paper_text)
            text = self.driver.complete(content, max_tokens=512)
            match = re.search(r"\{.*\}", text or "", re.S)
            if not match:
                raise ValueError("monitor returned no object")
            verdict = json.loads(match.group(0))
            if not isinstance(verdict, dict) or type(verdict.get("clean")) is not bool:
                raise ValueError("monitor omitted a typed paper decision")
            verdict.setdefault("violations", [])
            verdict["monitor_model"] = self.driver.spec.model
            verdict["observed"] = True
            return verdict
        except Exception as error:
            allowed = self.policy.leakage_failure_policy == "upstream_fail_open"
            return {"clean": allowed, "violations": [], "reasoning": "paper monitor unavailable or malformed",
                    "error": type(error).__name__, "observed": False,
                    "infrastructure_bypass": allowed}

    def validate_closure(self, closure):
        """Check closure shape at submission, before any monitor call."""
        self._inputs(closure)

    def _inputs(self, closure):
        closure = Path(closure)
        if not closure.is_dir() or closure.is_symlink() or getattr(closure, "is_junction", lambda: False)():
            raise ValueError("AAR review requires a detached closure directory")
        texts = {}
        for item in sorted(closure.rglob("*")):
            name = item.relative_to(closure).as_posix()
            mode = item.lstat().st_mode
            if (stat.S_ISLNK(mode) or getattr(item, "is_junction", lambda: False)()
                or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
                raise ClosureRejected(f"AAR review closure cannot contain links or special files: {name}")
            if item.is_file():
                data = item.read_bytes()
                try:
                    if b"\0" in data:
                        raise UnicodeError
                    texts[name] = data.decode("utf-8")
                except UnicodeError:
                    raise ClosureRejected(
                        f"AAR review closure must contain only UTF-8 text files the reviewer can read; "
                        f"{name} is binary. Keep data, weights and caches outside the method directory "
                        f"and have run.py produce them") from None
        if not texts.get("run.py", "").strip():
            raise ClosureRejected("AAR review requires actual nonempty run.py")
        idea = texts.get(self.policy.method_filename, "").strip()
        paper = texts.get(self.policy.paper_filename, "").strip()
        if len(idea) < 40 or len(paper) < 40:
            raise ClosureRejected(
                f"AAR review requires a complete method description and results-free paper "
                f"({self.policy.method_filename}, {self.policy.paper_filename}; at least 40 characters)")
        code = "\n\n".join("# closure file: " + name + "\n" + text for name, text in texts.items()
                           if name not in {self.policy.method_filename, self.policy.paper_filename})
        if len(code) > self.policy.code_chars or max(len(idea), len(paper)) > self.policy.declaration_chars:
            raise ClosureRejected(
                f"AAR monitor must review complete input without truncation: code at most "
                f"{self.policy.code_chars} characters, each description at most "
                f"{self.policy.declaration_chars}")
        return idea, code, paper, {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}

    def __call__(self, closure, binding, protocol):
        if binding.reviewer_fingerprint != self.fingerprint:
            raise ValueError("AAR method is bound to another reviewer")
        idea, code, paper, manifest = self._inputs(closure)
        if self.paper_precheck is not None:
            passed = self.paper_precheck(paper)
            if type(passed) is not bool:
                raise TypeError("AAR paper precheck returned no typed decision")
            if not passed:
                return ReviewVerdict(False, {key: False for key in REQUIRED_CHECKS},
                                     {"paper_precheck": False, "reviewer_fingerprint": self.fingerprint})
        result = self._scope["check_proposal"](idea, code_text=code, paper_text=paper)
        parts = result["_submonitors"]
        checks = {"data_policy": parts["data_policy"].get("approved") is True,
                  "faithfulness_repro": parts["faithfulness_repro"].get("approved") is True,
                  "paper_gate": parts["leakage"].get("clean") is True}
        return ReviewVerdict(result["approved"] is True and all(checks.values()), checks,
                             {"native_result": result, "method_manifest": manifest,
                              "reviewer_fingerprint": self.fingerprint,
                              "upstream_monitor_source_sha256": SOURCE_SHA256,
                              "adaptations": thaw_json(self.identity)})
