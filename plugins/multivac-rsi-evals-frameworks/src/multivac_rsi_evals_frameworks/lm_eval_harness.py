"""Host-only adapter for EleutherAI lm-evaluation-harness.

The adapter does not import ``lm_eval``. The evaluator image supplies that
dependency and runs the configured command. This keeps the platform package
small while still standardizing the library's result JSON into the platform
receipt and feedback contracts.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.monitor import payload_digest


class LmEvalRuntimeError(RuntimeError):
    pass


_ENDPOINT_MODELS = frozenset({
    "local-completions",
    "local-chat-completions",
    "openai-completions",
    "openai-chat-completions",
})
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_ENV = frozenset({"OPENAI_API_KEY"})


def _validate_base_url(value: object) -> str:
    if not isinstance(value, str) or not value or any(ord(ch) < 32 or ch.isspace() for ch in value):
        raise LmEvalRuntimeError("base_url must be an http:// or https:// URL without whitespace or control characters")
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise LmEvalRuntimeError("base_url must use http:// or https:// with a non-empty host")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise LmEvalRuntimeError("base_url must not contain embedded credentials")
    return value


def _validate_env_name(value: object) -> str:
    if not isinstance(value, str) or not _ENV_NAME.fullmatch(value):
        raise LmEvalRuntimeError("api_key_env must name a valid environment variable")
    return value


def _json_option(value, label):
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        raise LmEvalRuntimeError(label + ' must be an object with nonempty string keys')
    try:
        return json.dumps(thaw_json(freeze_json(value)), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise LmEvalRuntimeError(label + ' must contain finite JSON values') from error


def _native_options(runtime, *, candidate_kind: str = "final_model"):
    if "api_key" in runtime:
        raise LmEvalRuntimeError("api_key is not allowed in evaluator_runtime; use api_key_env")
    allowed = {'fingerprint','image','python','model','model_args','limit','batch_size','num_fewshot',
        'seed','apply_chat_template','fewshot_as_multiturn','log_samples','timeout_s','env',
        'version','dependencies','dependency_lock','command','samples','gen_kwargs',
        'include_path','include_path_sha256','device','system_instruction','api_key_env'}
    if set(runtime)-allowed:
        raise LmEvalRuntimeError('unknown native lm-eval runtime fields')
    for field in ('python','model','device','system_instruction'):
        if field in runtime and (not isinstance(runtime[field], str) or not runtime[field].strip()):
            raise LmEvalRuntimeError(field + ' must be a nonempty string')
    for field in ('fewshot_as_multiturn','log_samples'):
        if field in runtime and type(runtime[field]) is not bool:
            raise LmEvalRuntimeError(field + ' must be boolean')
    template=runtime.get('apply_chat_template')
    if template is not None and type(template) is not bool and (not isinstance(template,str) or not template.strip()):
        raise LmEvalRuntimeError('apply_chat_template must be boolean or a nonempty template name')
    if runtime.get('fewshot_as_multiturn') and not template:
        raise LmEvalRuntimeError('fewshot_as_multiturn requires apply_chat_template')
    limit=runtime.get('limit')
    if limit is not None and (type(limit) not in (int,float) or not math.isfinite(limit) or limit<=0
                              or limit>=1 and int(limit)!=limit):
        raise LmEvalRuntimeError('limit must be a positive integer count or a fraction between zero and one')
    count=runtime.get('num_fewshot')
    if count is not None and (type(count) is not int or count<0):
        raise LmEvalRuntimeError('num_fewshot must be a nonnegative integer')
    batch=runtime.get('batch_size')
    if batch is not None and not (type(batch) is int and batch>0 or isinstance(batch,str)
                                  and re.fullmatch(r'auto(?::[1-9][0-9]*)?',batch)):
        raise LmEvalRuntimeError('batch_size must be a positive integer, auto or auto:<positive integer>')
    seed=runtime.get('seed')
    if seed is not None:
        parts=str(seed).split(',')
        if (type(seed) not in (int,str) or len(parts) not in (1,3,4)
                or any(not re.fullmatch(r'-?[0-9]+|None',part.strip()) for part in parts)):
            raise LmEvalRuntimeError('seed must be an integer or one, three or four integer/None seed values')
    samples=runtime.get('samples')
    if samples is not None:
        if limit is not None:
            raise LmEvalRuntimeError('samples and limit cannot both be configured')
        if (not isinstance(samples,Mapping) or not samples
                or any(not isinstance(task,str) or not task.strip() or not isinstance(ids,(list,tuple))
                       or not ids or any(type(index) is not int or index<0 for index in ids)
                       or len(set(ids))!=len(ids) for task,ids in samples.items())):
            raise LmEvalRuntimeError('samples must map task names to unique nonnegative integer indices')
    include=runtime.get('include_path')
    digest=runtime.get('include_path_sha256')
    if include is not None or digest is not None:
        if (not isinstance(include,str) or not include.strip() or not isinstance(digest,str)
                or not re.fullmatch(r'[a-f0-9]{64}',digest)):
            raise LmEvalRuntimeError('include_path requires its configured include_path_sha256')
    for field in ('model_args','gen_kwargs'):
        if field in runtime:
            _json_option(runtime[field],field)
    if 'api_key_env' in runtime and runtime['api_key_env'] is not None:
        if candidate_kind != 'endpoint':
            raise LmEvalRuntimeError('api_key_env is only allowed when candidate_kind is endpoint')
        _validate_env_name(runtime['api_key_env'])
    model = runtime.get('model')
    if candidate_kind == 'endpoint':
        selected_model = 'local-completions' if model is None else model
        if selected_model not in _ENDPOINT_MODELS:
            raise LmEvalRuntimeError('endpoint candidate_kind requires an endpoint model, got ' + repr(selected_model))
        model_args = runtime.get('model_args') or {}
        if 'api_key' in model_args:
            raise LmEvalRuntimeError('raw api_key is not allowed in model_args; use api_key_env')
        if 'base_url' in model_args:
            _validate_base_url(model_args['base_url'])
    else:
        if model in _ENDPOINT_MODELS:
            raise LmEvalRuntimeError('endpoint model ' + repr(model) + ' requires candidate_kind endpoint')
        model_args = runtime.get('model_args') or {}
        if 'api_key' in model_args:
            raise LmEvalRuntimeError('raw api_key is not allowed in model_args')


def _numeric_metrics(results: Mapping[str, object]) -> dict[str, float]:
    out: dict[str, float] = {}
    for task, values in results.items():
        if not isinstance(values, Mapping):
            continue
        for metric, value in values.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                out[f"{task}.{metric}"] = float(value)
    return out


def _candidate_digest(candidate: object, *, required: bool) -> str | None:
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        if required:
            raise LmEvalRuntimeError("lm-eval candidate model is missing")
        return None
    if path.is_symlink():
        raise LmEvalRuntimeError("lm-eval candidate cannot be a symlink")
    if path.is_dir():
        files = 0
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise LmEvalRuntimeError("lm-eval candidate contains an unsafe file type")
            files += item.is_file()
        if not files:
            raise LmEvalRuntimeError("lm-eval candidate model is empty")
    elif not path.is_file():
        raise LmEvalRuntimeError("lm-eval candidate is not a regular file or directory")
    return payload_digest(kind="final_model", answers={}, path=path)


def _endpoint_candidate(candidate: object, native_model_args: Mapping[str, object], *, required: bool) -> tuple[str | None, dict[str, object]]:
    if candidate is None:
        if required:
            if "base_url" not in native_model_args or "model" not in native_model_args:
                raise LmEvalRuntimeError("endpoint scoring without a candidate requires model and base_url in model_args")
            model = native_model_args["model"]
            if not isinstance(model, str) or not model.strip():
                raise LmEvalRuntimeError("lm-eval endpoint model_args requires a nonempty model")
            _validate_base_url(native_model_args["base_url"])
        return None, {}
    digest: str | None = None
    if isinstance(candidate, Mapping):
        raw = dict(candidate)
    else:
        path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
        if path is None or not path.exists() or path.is_symlink() or not path.is_file():
            raise LmEvalRuntimeError("lm-eval endpoint candidate must be a regular JSON file")
        digest = payload_digest(kind="endpoint", answers={}, path=path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise LmEvalRuntimeError("lm-eval endpoint candidate must contain valid JSON") from error
    if not isinstance(raw, Mapping):
        raise LmEvalRuntimeError("lm-eval endpoint candidate must be a JSON object")
    if "api_key" in raw or "pretrained" in raw:
        raise LmEvalRuntimeError("lm-eval endpoint candidate cannot set api_key or pretrained")
    ep_raw = raw["endpoint"] if isinstance(raw.get("endpoint"), Mapping) else raw
    if "endpoint" in raw and not isinstance(raw["endpoint"], Mapping):
        raise LmEvalRuntimeError("lm-eval candidate endpoint field must be an object")
    if "api_key" in ep_raw or "pretrained" in ep_raw:
        raise LmEvalRuntimeError("lm-eval endpoint candidate cannot set api_key or pretrained")
    model = ep_raw.get("model")
    base_url = ep_raw.get("base_url")
    if not isinstance(model, str) or not model.strip():
        raise LmEvalRuntimeError("lm-eval endpoint candidate requires a nonempty model")
    _validate_base_url(base_url)
    out: dict[str, object] = {}
    for k, v in ep_raw.items():
        if not isinstance(k, str) or not k:
            raise LmEvalRuntimeError("lm-eval endpoint candidate keys must be nonempty strings")
        out[k] = v
    out["model"] = model
    out["base_url"] = base_url
    return digest, out


@dataclass
class LmEvalHarnessAdapter:
    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "lm_eval_harness"
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    native_cli: bool = False
    expected_versions: Mapping[str, str] = field(default_factory=dict)
    native_model_args: Mapping[str, object] = field(default_factory=dict)
    selected_samples: Mapping[str, object] = field(default_factory=dict)
    include_path: str | None = None
    include_path_sha256: str | None = None
    candidate_kind: str = "final_model"
    api_key_env: str | None = None
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "@sha256:" not in str(self.evaluator_fingerprint):
            raise ValueError("lm-eval evaluator_fingerprint must be digest-pinned")
        if not self.command:
            raise ValueError("lm-eval command is required")
        if type(self.timeout_s) is not int or self.timeout_s<=0:
            raise ValueError('lm-eval timeout_s must be a positive integer')
        if not isinstance(self.expected_versions, Mapping) or any(
            not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name)
            or not isinstance(version,str) or not version.strip()
            for name,version in self.expected_versions.items()):
            raise ValueError('lm-eval dependency versions must be explicit package/version strings')
        for name in ('native_model_args','selected_samples'):
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        _json_option(self.native_model_args,'model_args')
        if 'pretrained' in self.native_model_args:
            raise LmEvalRuntimeError('pretrained is bound to the submitted candidate')
        if 'api_key' in self.native_model_args:
            raise LmEvalRuntimeError('raw api_key is not allowed in model_args; use api_key_env')
        if self.candidate_kind not in {'weights', 'final_model', 'endpoint'}:
            raise LmEvalRuntimeError('unsupported lm-eval candidate_kind: ' + repr(self.candidate_kind))
        if set(self.env) & _RESERVED_ENV:
            raise LmEvalRuntimeError('OPENAI_API_KEY cannot be set in env; use api_key_env')
        if self.api_key_env is not None:
            if self.candidate_kind != 'endpoint':
                raise LmEvalRuntimeError('api_key_env is only allowed when candidate_kind is endpoint')
            _validate_env_name(self.api_key_env)

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "LmEvalHarnessAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise LmEvalRuntimeError("target.evaluator_runtime is required")
        if "api_key" in runtime:
            raise LmEvalRuntimeError("api_key is not allowed in evaluator_runtime; use api_key_env")
        candidate_kind = str(target.get("candidate_kind") or "final_model")
        if candidate_kind not in {"weights", "final_model", "endpoint"}:
            raise LmEvalRuntimeError("unsupported lm-eval candidate_kind: " + repr(candidate_kind))
        command = runtime.get("command")
        native_cli = command is None
        timeout=runtime.get('timeout_s',7200)
        if type(timeout) is not int or timeout<=0:
            raise LmEvalRuntimeError('timeout_s must be a positive integer')
        environment=runtime.get('env',{})
        if not isinstance(environment,Mapping) or any(not isinstance(key,str) or not key or
                not isinstance(value,str) for key,value in environment.items()):
            raise LmEvalRuntimeError('env must map nonempty names to strings')
        if set(environment) & _RESERVED_ENV:
            raise LmEvalRuntimeError("OPENAI_API_KEY is set by this adapter from api_key_env, not env")
        if command is None:
            _native_options(runtime, candidate_kind=candidate_kind)
            model_args = dict(runtime.get("model_args") or {})
            if "pretrained" in model_args:
                raise LmEvalRuntimeError("pretrained is bound to the submitted candidate")
            default_model = "local-completions" if candidate_kind == "endpoint" else "hf"
            command = [str(runtime.get("python") or sys.executable), "-m", "lm_eval", "--model", str(runtime.get("model") or default_model),
                       "--model_args", "{model_args}", "--tasks", "{suite}", "--output_path", "{results_dir}"]
            for option in ("limit", "batch_size", "num_fewshot", "seed"):
                if runtime.get(option) is not None:
                    command.extend(["--" + option, str(runtime[option])])
            for option in ("fewshot_as_multiturn", "log_samples"):
                if runtime.get(option) is True:
                    command.append("--" + option)
            template=runtime.get('apply_chat_template')
            if template:
                command.append('--apply_chat_template')
                if isinstance(template,str):command.append(template)
            for option in ('include_path','device','system_instruction'):
                if runtime.get(option) is not None:command.extend(['--'+option,runtime[option]])
            for option in ('samples','gen_kwargs'):
                if runtime.get(option) is not None:command.extend(['--'+option,_json_option(runtime[option],option)])
        elif not isinstance(command, (list, tuple)) or not command:
            raise LmEvalRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise LmEvalRuntimeError("evaluator fingerprint or image is required")
        dependencies=runtime.get('dependencies',{})
        if not isinstance(dependencies, Mapping):
            raise LmEvalRuntimeError('lm-eval dependencies must be a version mapping')
        pins=dict(dependencies)
        if 'version' in runtime:
            version=runtime['version']
            if not isinstance(version,str) or not version.strip():
                raise LmEvalRuntimeError('lm-eval version must be explicit')
            if 'lm_eval' in pins and pins['lm_eval']!=version:
                raise LmEvalRuntimeError('lm-eval library version declarations conflict')
            pins['lm_eval']=version
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(x) for x in command),
            timeout_s=timeout,
            env=dict(environment),
            native_cli=native_cli,
            expected_versions=pins,
            native_model_args=runtime.get('model_args',{}) if native_cli else {},
            selected_samples=runtime.get('samples',{}) if native_cli else {},
            include_path=runtime.get('include_path') if native_cli else None,
            include_path_sha256=runtime.get('include_path_sha256') if native_cli else None,
            candidate_kind=candidate_kind,
            api_key_env=(_validate_env_name(runtime['api_key_env']) if runtime.get('api_key_env') is not None else None),
        )

    def _verify_task_source(self):
        if self.include_path is None:return None
        if not Path(self.include_path).is_dir():
            raise LmEvalRuntimeError('lm-eval include_path must be a task directory')
        digest=_candidate_digest(self.include_path,required=True)
        if digest!=self.include_path_sha256:
            raise LmEvalRuntimeError('lm-eval custom task source differs from configured identity')
        return digest

    def _verify_versions(self, run, env):
        if not self.expected_versions:return {}
        # Probe the same interpreter and environment as the selected command.
        # Reading distribution metadata never imports model/library code.
        script='import json,sys;from importlib.metadata import version;print(json.dumps({name:version(name) for name in json.loads(sys.argv[1])}))'
        try:
            result=subprocess.run([self.command[0],'-c',script,json.dumps(sorted(self.expected_versions))],
                cwd=str(run),env=env,capture_output=True,text=True,timeout=min(self.timeout_s,60),check=False)
        except (OSError,subprocess.TimeoutExpired) as error:
            raise LmEvalRuntimeError('lm-eval dependency version probe failed') from error
        if result.returncode!=0:
            raise LmEvalRuntimeError('lm-eval declared dependency is unavailable')
        try:observed=json.loads(result.stdout)
        except ValueError as error:raise LmEvalRuntimeError('lm-eval dependency probe returned invalid metadata') from error
        if observed!=dict(self.expected_versions):
            raise LmEvalRuntimeError('lm-eval dependency version differs from configured protocol')
        return observed

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(dict(target), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, results_path: Path,
              run_dir: Path, target: Mapping[str, object], results_dir: Path | None = None,
              endpoint_args: Mapping[str, object] | None = None) -> list[str]:
        if self.candidate_kind == "endpoint":
            merged_model_args = {**thaw_json(self.native_model_args), **dict(endpoint_args or {})}
            if "pretrained" in merged_model_args or "api_key" in merged_model_args:
                raise LmEvalRuntimeError("endpoint model_args cannot contain pretrained or api_key")
            model_args_json = _json_option(merged_model_args, "model_args")
        else:
            model_args_json = _json_option({"pretrained": str(candidate), **thaw_json(self.native_model_args)}, "model_args")
        replacements = {
            "{candidate}": str(candidate),
            "{target}": str(target_path),
            "{results}": str(results_path),
            "{results_dir}": str(results_dir or run_dir / "lm_eval_output"),
            "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
            "{model_args}": model_args_json,
        }
        argv = []
        official=self.native_cli and self.command[1:3]==('-m','lm_eval')
        for index,token in enumerate(self.command):
            if official:
                # Only these generated option values are templates. User text,
                # generation stops and directory names are literal JSON/argv.
                previous=self.command[index-1] if index else None
                marker={'--model_args':'{model_args}','--tasks':'{suite}',
                        '--output_path':'{results_dir}'}.get(previous)
                argv.append(replacements[marker] if marker==token else token)
                continue
            # Substitute only original markers; candidate paths can contain braces.
            argv.append(re.sub(r'\{(?:candidate|target|results|results_dir|run_dir|suite|split|model_args)\}',
                               lambda match: replacements[match.group()],token))
        return argv

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        task_source_digest=self._verify_task_source()
        if self.candidate_kind == "endpoint":
            candidate_digest, endpoint_args = _endpoint_candidate(
                candidate, self.native_model_args, required=self.native_cli
            )
        else:
            candidate_digest = _candidate_digest(candidate, required=self.native_cli)
            endpoint_args = {}
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
            and context.get("candidate_sha256") is not None
            and context["candidate_sha256"] != candidate_digest):
            raise LmEvalRuntimeError("lm-eval candidate differs from frozen submission")
        secret = ""
        if self.api_key_env:
            secret = os.environ.get(self.api_key_env, "").strip()
            if not secret:
                raise LmEvalRuntimeError(
                    "lm-eval endpoint key environment variable " + self.api_key_env + " is unset or empty"
                )
        def _redact(text: object) -> str:
            raw_text = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else str(text or "")
            return raw_text.replace(secret, "<redacted>") if secret else raw_text

        target_path = self.prepare(target, run_dir=run)
        results_path = run / "results.json"
        results_path.unlink(missing_ok=True)
        results_dir = run / ("lm_eval_output_" + uuid.uuid4().hex[:12])
        env = os.environ.copy()
        env.update(self.env)
        if secret:
            env["OPENAI_API_KEY"] = secret
        observed_versions=self._verify_versions(run,env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           results_path=results_path, run_dir=run, target=target,
                           results_dir=results_dir, endpoint_args=endpoint_args),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_text(_redact(value), encoding="utf-8")
            raise LmEvalRuntimeError(f"lm-eval timed out after {self.timeout_s}s") from exc
        (run / "stdout.log").write_text(_redact(proc.stdout), encoding="utf-8")
        (run / "stderr.log").write_text(_redact(proc.stderr), encoding="utf-8")
        if proc.returncode != 0:
            raise LmEvalRuntimeError(
                f"lm-eval exited {proc.returncode}: {_redact(proc.stderr or proc.stdout or '')[-1000:]}"
            )
        if not results_path.is_file():
            native_files = list(results_dir.rglob("results*.json")) if results_dir.is_dir() else []
            if len(native_files) != 1:
                raise LmEvalRuntimeError("lm-eval did not write one unambiguous results JSON")
            results_path.write_bytes(native_files[0].read_bytes())
        try:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LmEvalRuntimeError("invalid lm-eval results JSON") from exc
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, Mapping):
            raise LmEvalRuntimeError("lm-eval results JSON needs a results object")
        if candidate_digest is not None:
            if self.candidate_kind == "endpoint":
                re_digest, _ = _endpoint_candidate(candidate, self.native_model_args, required=self.native_cli)
                if re_digest != candidate_digest:
                    raise LmEvalRuntimeError("lm-eval candidate changed during evaluation")
            elif _candidate_digest(candidate, required=True) != candidate_digest:
                raise LmEvalRuntimeError("lm-eval candidate changed during evaluation")
            native_digest = raw.get("model_fingerprint")
            if native_digest is not None and native_digest != candidate_digest:
                raise LmEvalRuntimeError("lm-eval native model fingerprint differs from candidate")
        metrics = _numeric_metrics(results)
        if not metrics:
            raise LmEvalRuntimeError("lm-eval results contain no numeric metrics")
        if task_source_digest is not None:self._verify_task_source()
        if observed_versions and self._verify_versions(run,env)!=observed_versions:
            raise LmEvalRuntimeError('lm-eval dependency versions changed during scoring')
        # The official CLI chooses splits through task definitions, not a
        # --split flag. Verify its actual task configs rather than silently
        # claiming that the target's declared split was executed.
        actual_splits = {}
        if self.native_cli:
            configs = raw.get("configs") or {}
            for task in results:
                config = configs.get(task)
                if not isinstance(config, Mapping):
                    raise LmEvalRuntimeError("lm-eval results lack the executed task configuration")
                actual = config.get("test_split") or config.get("validation_split")
                actual_splits[str(task)] = actual
                if target.get("split") and actual != target["split"]:
                    raise LmEvalRuntimeError(f"lm-eval task {task} executed split={actual!r}, expected {target['split']!r}")
        metadata = {"library": "lm-evaluation-harness", "returncode": proc.returncode,
                    "samples": raw.get("n-samples", {}), "task_versions": raw.get("versions", {}),
                    "actual_splits": actual_splits}
        if self.selected_samples:
            counts=raw.get('n-samples')
            for task,indices in self.selected_samples.items():
                count=counts.get(task) if isinstance(counts,Mapping) else None
                if task not in results or not isinstance(count,Mapping) or type(count.get('effective')) is not int or count['effective']!=len(indices):
                    raise LmEvalRuntimeError('lm-eval executed sample count differs from configured selection')
            metadata['requested_samples']=thaw_json(self.selected_samples)
        if task_source_digest is not None:metadata['custom_task_source_sha256']=task_source_digest
        if observed_versions:metadata['dependency_versions']=observed_versions
        receipt_path = run / "receipt.json"
        receipt_raw = {
            "schema": "multivac_rsi.evaluator_receipt.v1",
            "adapter": self.name,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "model_fingerprint": candidate_digest or raw.get("model_fingerprint"),
            "metrics": metrics,
            "source_results": str(results_path),
            "metadata": metadata,
        }
        receipt_path.write_text(json.dumps(receipt_raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=self.evaluator_fingerprint,
            model_fingerprint=(candidate_digest or (None if raw.get("model_fingerprint") is None else str(raw["model_fingerprint"]))),
            metrics=metrics,
            artifact=str(receipt_path),
            metadata=metadata,
        )
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            names = {str(item) for item in allowed}
            metrics = {key: value for key, value in receipt.metrics.items() if key in names}
        else:
            metrics = dict(receipt.metrics)
        return {"metrics": metrics}


def capabilities():
    """What the lm-eval backend accepts, declared once.

    ``default_evaluation_registry`` builds the bound backend's capabilities
    with this, and the ``lm-eval`` evaluation plugin group declares the same
    object to the preflight, so the two cannot drift apart.
    """
    from multivac_rsi.evaluation_backend import EvaluationCapabilities
    return EvaluationCapabilities(name="lm_eval_harness", modalities=frozenset({"llm"}),
                                  candidate_kinds=frozenset({"weights", "final_model", "endpoint"}))


__all__ = ["LmEvalHarnessAdapter", "LmEvalRuntimeError", "capabilities"]
