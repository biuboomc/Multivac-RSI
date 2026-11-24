"""Trusted lease-side runner. No platform installation in the model venv needed."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import runpy
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
import wave

REVISION = "920cb49d016aca727f4c6fe24fe17f82a8bcdf99"
DEFAULT_SCORE_POLICY = "require_all_eligible"


def validate_score_policy(value):
    if value not in (DEFAULT_SCORE_POLICY, "upstream_sealed"):
        raise ValueError("score_policy must be require_all_eligible or upstream_sealed")
    return value


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_cases(root, cases):
    root = Path(root).resolve()
    for case in cases:
        path = (root / case["path"]).resolve()
        if not path.is_relative_to(root) or sha(path) != case["sha256"]:
            raise ValueError("pinned benchmark case changed")


def weight_files(path):
    path = Path(path)
    index = path / "model.safetensors.index.json"
    names = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) for name in names):
        raise ValueError("checkpoint must contain safe tensor model shards")
    if any(not (path / name).is_file() or (path / name).is_symlink() or not (path / name).stat().st_size for name in names):
        raise ValueError("checkpoint has missing/empty/symlinked model shards")
    return names | ({index.name} if index.exists() else set())


def validate_checkpoint(path):
    path = Path(path)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("a full MiniCPM-o checkpoint is required")
    config = read(path / "config.json")
    if config.get("model_type") not in {"minicpmo", "minicpm_o"}:
        raise ValueError("checkpoint is not a MiniCPM-o model")
    return weight_files(path)


def hydrate_checkpoint(base, candidate, destination):
    """Only tensor shards come from the candidate; executable code is the pinned base's."""
    base, candidate, destination = map(Path, (base, candidate, destination))
    validate_checkpoint(base)
    names = validate_checkpoint(candidate)
    if read(base / "config.json") != read(candidate / "config.json"):
        raise ValueError("candidate changed the fixed model architecture/configuration")
    destination.mkdir(parents=True)
    for source in base.rglob("*"):
        if source.is_symlink():
            raise ValueError("base checkpoint must be materialized, not symlinked")
        if source.is_file() and not (source.parent == base and source.name in weight_files(base)):
            out = destination / source.relative_to(base)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out)
    for name in names:
        shutil.copyfile(candidate / name, destination / name)
    return destination


def apply_upstream_checkpoint_code(checkout, destination):
    """Match the pinned release's scripts/download_weights.py on a private copy."""
    tree = REVISION + ':adapters/native/minicpm/checkpoint_code'
    git = ['git', '-C', str(checkout)]
    names = subprocess.check_output([*git, 'ls-tree', '-z', '--name-only', tree]).split(b'\0')
    changes = {}
    for encoded in names:
        name = os.fsdecode(encoded)
        if not name.endswith('.py'):
            continue
        if Path(name).name != name or not name[:-3].isidentifier():
            raise ValueError('invalid upstream checkpoint module')
        data = subprocess.check_output([*git, 'show', f'{tree}/{name}'])
        path = Path(destination) / name
        changes[name] = {'base_sha256': sha(path) if path.is_file() else None,
                         'serving_sha256': hashlib.sha256(data).hexdigest()}
        path.write_bytes(data)
    if 'modeling_minicpmo.py' not in changes:
        raise ValueError('missing pinned MiniCPM-o serving overlay')
    return changes


def unit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid benchmark metric")
    return float(value)


def collect_results(output, cases, from_rice, *, score_policy=DEFAULT_SCORE_POLICY, eligibility_path=None):
    validate_score_policy(score_policy)
    rows = []
    eligibility = []
    for case in cases:
        folder = Path(output) / "minicpm" / case["subset"] / "baseline/formal" / case["id"]
        seal = read(folder / "release_receipt.json")
        if seal.get("complete") is not True or seal.get("transport") != "audio":
            raise ValueError("incomplete audio episode cannot enter the score denominator")
        for name, field in (("score.json", "score_sha256"), ("rice_score.json", "rice_sha256"),
                            ("atc_score.json", "atc_sha256"), ("audio/both.wav", "audio_sha256")):
            if sha(folder / name) != seal.get(field):
                raise ValueError("sealed benchmark evidence changed")
        with wave.open(str(folder / "audio/both.wav"), "rb") as wav:
            if wav.getnchannels() != 2 or wav.getnframes() == 0:
                raise ValueError("missing actual stereo audio")
        score, rice, atc = (read(folder / name) for name in ("score.json", "rice_score.json", "atc_score.json"))
        if score.get("evaluation_valid") is not True:
            raise ValueError("invalid evaluation cannot enter the score denominator")
        flags = {k: score.get(k) for k in ("valid_model_result", "eligible_for_model_score_denominator")}
        if any(type(value) is not bool for value in flags.values()):
            raise ValueError("missing or invalid upstream model eligibility flags")
        if case["subset"] == "tool_augmented" and score.get("adapted_tool_protocol") != "minicpmo-native-text-tool-v1":
            raise ValueError("native tool episode did not use the configured tool contract")
        if type(score.get("task_success")) is not bool or score["task_success"] != seal.get("task_success"):
            raise ValueError("invalid task-success verdict")
        if rice.get("measurement_track") != "audio-logical" or rice.get("voice_comparable") is not True:
            raise ValueError("text diagnostics cannot be reported as voice evaluation")
        expected = from_rice(rice)
        row = {"id": case["id"], "subset": case["subset"], "task_success_rate": float(score["task_success"]),
               "strictly_eligible": all(flags.values())}
        for key in ("attribution_score", "threading_score", "coordination_score"):
            if unit(atc[key]) != unit(expected[key]):
                raise ValueError("ATC does not match upstream RICE mapping")
            row[key] = unit(atc[key])
        # Authorization is a separate diagnostic, never folded into TS again.
        if "authorization_success" in score:
            if type(score["authorization_success"]) is not bool:
                raise ValueError("invalid authorization diagnostic")
            row["authorization_success_rate"] = float(score["authorization_success"])
        rows.append(row)
        eligibility.append({"id": case["id"], "subset": case["subset"], **flags,
                            "interaction_mechanism_realized": score.get("interaction_mechanism_realized"),
                            "termination_state": score.get("termination_state")})
    if not rows:
        raise ValueError("cannot score an empty split")
    eligible_count = sum(r["strictly_eligible"] for r in rows)
    if eligibility_path is not None:
        write(eligibility_path, {"score_policy": score_policy, "sealed": len(rows),
                                 "strictly_eligible": eligible_count, "cases": eligibility})
    if score_policy == "require_all_eligible" and eligible_count != len(rows):
        raise ValueError(f"strict score denominator requires every case to qualify; "
                         f"{eligible_count}/{len(rows)} sealed episodes are eligible")
    metrics = {}
    for subset in (None, "tool_free", "tool_augmented"):
        chosen = [r for r in rows if subset is None or r["subset"] == subset]
        if not chosen:
            continue
        prefix = "" if subset is None else subset + "."
        for key in ("task_success_rate", "attribution_score", "threading_score", "coordination_score"):
            metrics[prefix + key] = sum(r[key] for r in chosen) / len(chosen)
        if all("authorization_success_rate" in r for r in chosen):
            metrics[prefix + "authorization_success_rate"] = sum(r["authorization_success_rate"] for r in chosen) / len(chosen)
        metrics[prefix + "case_count"] = len(chosen)
        metrics[prefix + "strict_eligible_case_count"] = sum(r["strictly_eligible"] for r in chosen)
        metrics[prefix + "strict_eligibility_rate"] = metrics[prefix + "strict_eligible_case_count"] / len(chosen)
    return metrics, rows


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def service(argv, *, env, cwd, log, health_url, token, timeout_s=900):
    with Path(log).open("wb") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + timeout_s
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while True:
                if process.poll() is not None:
                    raise RuntimeError("native service stopped before readiness; see private log")
                try:
                    request = urllib.request.Request(health_url, headers={"Authorization": "Bearer " + token})
                    with opener.open(request, timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("service readiness deadline")
                time.sleep(.25)
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def evaluate(candidate, target, run_dir):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mu-work-', dir=run_dir.parent) as scratch:
        return _evaluate(candidate, target, run_dir, Path(scratch))


def _evaluate(candidate, target, run_dir, scratch):
    options = target["evaluator_runtime"]["mu_bench"]
    score_policy = validate_score_policy(options.get("score_policy", DEFAULT_SCORE_POLICY))
    original = Path(options["benchmark_root"])
    revision = subprocess.check_output(["git", "-C", str(original), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("evaluator image contains the wrong mu-Bench revision")
    if subprocess.check_output(["git", "-C", str(original), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("evaluator image contains modified upstream code")
    cases = [c for c in options["catalog"]["cases"] if c["split"] == target["split"] and c["subset"] in options["subsets"]]
    if not cases:
        raise ValueError("no cases in the configured split")
    verify_cases(original, cases)
    # The compute transport collects run_dir in full. Keep the disposable
    # upstream copy and hydrated model outside it: the frozen candidate already
    # has its own artifact, and re-exporting these would duplicate tens of GB.
    source = scratch / "upstream"
    shutil.copytree(original, source, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv*", "outputs", "external"))
    overlay = runpy.run_path(options["overlay"])["apply"](source, options["native_tools"])
    model = hydrate_checkpoint(options["base"], candidate, scratch / "native-model")
    model_overlay = apply_upstream_checkpoint_code(original, model)
    private = scratch / "private-services"
    private.mkdir(mode=0o700)
    native_key, gateway_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    try:
        for name, value in (("native.key", native_key), ("tts.key", os.environ["MULTIVAC_TTS_TOKEN"])):
            path = private / name
            path.write_text(value, encoding="utf-8")
            path.chmod(0o600)
        tts = {**options["tts_endpoint"], "api_key_file": str(private / "tts.key")}
        write(private / "tts.json", tts)
        gateway_port = port()
        bypass = ",".join(filter(None, (os.environ.get("NO_PROXY", ""), "localhost", "127.0.0.1",
            urlsplit(os.environ["MULTIVAC_EVAL_TEXT_URL"]).hostname, urlsplit(options["asr_base_url"]).hostname,
            urlsplit(tts["base_url"]).hostname)))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NO_PROXY=bypass, no_proxy=bypass,
                   TEXT_API_KEY=os.environ["MULTIVAC_EVAL_TEXT_TOKEN"], TEXT_BASE_URL=os.environ["MULTIVAC_EVAL_TEXT_URL"],
                   MUBENCH_GATEWAY_KEY=gateway_key, ASR_BASE_URL=options["asr_base_url"],
                   ASR_API_KEY=os.environ["MULTIVAC_ASR_TOKEN"], MULTIVAC_GATEWAY_TOKEN=gateway_key)
        gateway_url = "http://127.0.0.1:%d" % gateway_port
        with service([sys.executable, str(source / "services/gateway.py"), "--port", str(gateway_port)],
                     env=env, cwd=source, log=run_dir / "gateway.log", health_url=gateway_url + "/health", token=gateway_key):
            for subset in options["subsets"]:
                selected = [c for c in cases if c["subset"] == subset]
                if not selected:
                    continue
                native_port = port()
                endpoint = private / (subset + ".endpoint.json")
                config = {"model": "minicpm", "loader_module": str(source / "adapters/native/minicpm/loader.py"),
                          "loader_sha256": sha(source / "adapters/native/minicpm/loader.py"),
                          "backend_args": {"model": "minicpm", "model_path": str(model),
                                           "ref_audio": str(model / "assets/HT_ref_audio.wav")},
                          "multivac_native_tools": subset == "tool_augmented"}
                write(private / "model.json", config)
                native_env = {**env, "MULTIVAC_NATIVE_TOOLS": "1" if subset == "tool_augmented" else "0"}
                # The model process authenticates with its loopback token file. Only
                # the benchmark runner and gateway need credentials for other services.
                native_service_env = native_env.copy()
                for secret_name in ("RSI_DRIVER_KEY", "TEXT_API_KEY", "ASR_API_KEY", "MUBENCH_GATEWAY_KEY",
                                    "MULTIVAC_GATEWAY_TOKEN", "MULTIVAC_EVAL_TEXT_TOKEN", "MULTIVAC_ASR_TOKEN",
                                    "MULTIVAC_TTS_TOKEN"):
                    native_service_env.pop(secret_name, None)
                argv = [options["native_python"], str(source / "services/native/server.py"), "--model", "minicpm",
                        "--config", str(private / "model.json"), "--output-root", str(run_dir / "native" / subset),
                        "--token-file", str(private / "native.key"), "--endpoint-file", str(endpoint), "--port", str(native_port)]
                with service(argv, env=native_service_env, cwd=source, log=run_dir / (subset + ".native.log"),
                             health_url="http://127.0.0.1:%d/health" % native_port, token=native_key):
                    cfg = {"output_root": str(run_dir / "episodes"), "auto_cleanup": True,
                           "case_timeout_seconds": options["case_timeout_s"],
                           "text": {"base_url": gateway_url + "/v1", "api_key": {"env": "MULTIVAC_GATEWAY_TOKEN"},
                                    "model": os.environ["MULTIVAC_EVAL_TEXT_MODEL"]},
                           "speech": {"tts_endpoint": str(private / "tts.json")},
                           "sut": {"provider": "native", "model": "minicpm", "transport": "audio", "endpoints": [str(endpoint)]}}
                    write(private / "run.json", cfg)
                    command = [sys.executable, "-m", "mubench", "run", "--config", str(private / "run.json"),
                               "--subset", subset, "--workers", "1"]
                    for case in selected:
                        command.extend(["--case", case["id"]])
                    with (run_dir / (subset + ".episodes.log")).open("wb") as log:
                        subprocess.run(command, cwd=source, env=native_env, stdout=log, stderr=subprocess.STDOUT,
                                       check=True, timeout=target["evaluator_runtime"]["timeout_s"])
        spec = importlib.util.spec_from_file_location("mu_metrics", source / "mubench/metrics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metrics, rows = collect_results(run_dir / "episodes", cases, module.from_rice,
                                        score_policy=score_policy, eligibility_path=run_dir / "eligibility.json")
        write(run_dir / "per_case.json", rows)
        write(run_dir / "protocol_receipt.json", {"upstream": REVISION, "overlay": overlay,
              "native_checkpoint_overlay": model_overlay,
              "tool_free_protocol": "upstream-native", "tool_augmented_protocol": "minicpmo-native-text-tool-v1",
              "candidate_sha256": target["execution_context"]["candidate_sha256"], "split": target["split"],
              "score_policy": score_policy,
              "counts": {s: sum(c["subset"] == s for c in cases) for s in options["subsets"]}})
        return metrics
    finally:
        shutil.rmtree(private)


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("candidate", "target", "receipt", "run-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    target = read(args.target)
    metrics = evaluate(args.candidate, target, args.run_dir)
    write(args.receipt, {"metrics": metrics, "evaluator_fingerprint": target["evaluator_runtime"]["fingerprint"],
                         "model_fingerprint": target["execution_context"]["candidate_sha256"]})


if __name__ == "__main__":
    main()
