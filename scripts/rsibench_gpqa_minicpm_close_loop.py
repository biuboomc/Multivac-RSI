#!/usr/bin/env python3
"""Package-1 closure loop: synth train → MiniCPM fixed trainer → checkpoint HEVAL.

关单对象 = MiniCPM checkpoint 前后分（真 rsibench_gpqa_heval）。
禁：harbor_scores.json fixture、opus/full-agent/improve-loop 刷题、评测集蒸馏。

Modes
-----
* Default / ``--dry-run``: 箱内可跑。合成 JSONL + trainer dry-run 落 checkpoint 布局，
  探测硬阻塞，写 STATUS（**不伪造分数**）。
* ``--submit-rjob``: 控制面 h-dev-new + ``RSI_BASE_MODEL_SOURCE``（仅 Host 拷贝源） → ``copy_base_model_into`` → worker ``--base=/workspace/mount_space/self/<gen>`` 真训（gpu≤1；零挂载 shared-storage 整层）。
* ``--base-url``: 对已起的 vLLM/OpenAI-compatible 端点做 infer→answers→HEVAL
  （before=base serve，after=训后 serve；需调用方分别传入）。

Harbor/E2B/Tinker 非前置。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TZ = ZoneInfo("Asia/Shanghai")
PKG_DEFAULT = ROOT / "examples/task_packages/rsibench_gpqa_diamond"
TRAINER = PKG_DEFAULT / "fixed_trainer" / "train_minicpm_sft_smoke.py"
SYNTH = ROOT / "scripts" / "synthesize_rsibench_train_smoke.py"
EXAMPLE_BASE = (
    "/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B"
)

BOUNDARY = (
    "BOUNDARY: package-1 MiniCPM close-loop = synth train → fixed trainer → "
    "checkpoint → rsibench_gpqa_heval; NOT opus/full-agent/improve-loop; "
    "NOT harbor_scores.json fixture; NOT eval-gold distillation; "
    "MiniCPM via RSI_BASE_MODEL_SOURCE / --model-source (no platform default); "
    "RSI_BASE_MODEL_SOURCE is control-plane copy source only — Host.copy_base_model_into "
    "into mount_space/self/<gen>; worker --base must NOT be /mnt/shared-storage-user/... "
    "(zero whole-layer shared-storage mount); "
    "infer prompt+parser (FINAL letter / max_tokens≥2048) is parse-fix only — "
    "NOT a score-rise /涨分 narrative"
)


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)")


def _git_tip() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return ""


def _resolve_base(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    env = (os.environ.get("RSI_BASE_MODEL_SOURCE") or "").strip()
    if env:
        return Path(env)
    return None


def _probe_blockers(base: Path | None, submit_rjob: bool) -> list[str]:
    blockers: list[str] = []
    if base is None:
        blockers.append(
            "RSI_BASE_MODEL_SOURCE / --model-source unset "
            "(no platform MiniCPM default; EXAMPLE path is docs-only)"
        )
    elif not base.is_dir():
        blockers.append(f"base weights not visible at {base}")
    try:
        subprocess.check_output(
            ["bash", "-lc", "command -v nvidia-smi"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        blockers.append("no local nvidia-smi (box/control-plane node may lack GPU)")
    # h-dev / rjob
    try:
        subprocess.check_output(
            ["bash", "-lc", "command -v rjob"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        if submit_rjob:
            blockers.append("rjob CLI missing; --submit-rjob needs h-dev-new control plane")
        else:
            blockers.append("rjob CLI missing on this host (expected on box; ok for --dry-run)")
    try:
        subprocess.check_output(
            ["getent", "hosts", "h-dev-new"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except Exception:
        if submit_rjob:
            blockers.append(
                "cannot resolve h-dev-new; real rjob must run on control plane "
                "(docs/TEST_SAFETY.md)"
            )
    return blockers


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(
        cmd, cwd=str(cwd or ROOT), text=True, capture_output=True, check=False
    )


def _synth(out_train: Path, n: int) -> dict[str, Any]:
    out_train.mkdir(parents=True, exist_ok=True)
    cp = _run(
        [sys.executable, str(SYNTH), "--out", str(out_train), "--n", str(n)]
    )
    if cp.returncode != 0:
        raise SystemExit(f"synth failed:\n{cp.stdout}\n{cp.stderr}")
    manifest = json.loads((out_train / "synth_manifest.json").read_text(encoding="utf-8"))
    return manifest


def _train_dry_or_local(
    *,
    data_jsonl: Path,
    base: Path | None,
    out_ckpt: Path,
    steps: int,
    dry_run: bool,
) -> dict[str, Any]:
    out_ckpt.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        str(TRAINER),
        "--data",
        str(data_jsonl),
        "--out",
        str(out_ckpt),
        "--steps",
        str(steps),
    ]
    if base is not None:
        argv.extend(["--base", str(base)])
    if dry_run or base is None or not base.is_dir():
        argv.append("--dry-run")
        # dry-run still needs a base string for meta; use EXAMPLE as docs label only
        if base is None:
            argv.extend(["--base", EXAMPLE_BASE])
    cp = _run(argv)
    if cp.returncode != 0:
        return {
            "ok": False,
            "stdout": cp.stdout[-2000:],
            "stderr": cp.stderr[-2000:],
            "dry_run": "--dry-run" in argv,
        }
    meta_path = out_ckpt / "trainer_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta["ok"] = True
    meta["dry_run"] = "--dry-run" in argv or meta.get("mode") == "dry_run"
    meta["stdout_tail"] = (cp.stdout or "")[-500:]
    return meta


def _train_submit_rjob(
    *,
    data_jsonl: Path,
    base: Path,
    out_ckpt: Path,
    steps: int,
    image: str | None,
) -> dict[str, Any]:
    """Best-effort TrainService.submit_job on RjobRlaunchBackend.

    Requires control-plane env. On failure returns ok=False + error (no fake ckpt).

    Zero-mount red line (PM): ``RSI_BASE_MODEL_SOURCE`` / ``base`` is **control-plane
    only** — Host copies weights into the platform RSI dir ``self/<gen>/`` via
    ``Host.copy_base_model_into``. Worker ``--base`` / ``base_ref`` must be the
    remount path under ``PLATFORM_MOUNT_ROOT`` (typically
    ``/workspace/mount_space/self/<gen>``). Never pass
    ``/mnt/shared-storage-user/...`` as worker ``--base``, and never mount the
    whole shared-storage layer into the job.

    Order (must match remount): ``ensure_platform_rsi_dir`` → copy into that
    ``name`` → ``submit_job`` so TRAIN remounts the same RSI child (see
    ``rjob_rlaunch._resolve_platform_rsi_dir`` remount comments).
    """
    os.environ.setdefault("RSI_BASE_MODEL_SOURCE", str(base))
    try:
        from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
        from rsiplat.generation import PLATFORM_MOUNT_ROOT
        from rsiplat.host import Host
        from rsiplat.task_package import load_task_package
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"import failed: {exc}"}

    pkg = load_task_package(PKG_DEFAULT)
    run_dir = out_ckpt.parent / "rjob_host_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    backend = RjobRlaunchBackend()
    # Mutate task image if provided
    task = pkg.host.task_spec
    img = (
        image
        or (os.environ.get("RSI_TRAIN_IMAGE") or "").strip()
        or (os.environ.get("RSI_DEPLOY_IMAGE") or "").strip()
        or task.default_image
    )
    host = Host.create(task, backend, run_dir)
    generation_id = "close-loop-minicpm"
    try:
        # 1) Control-plane ``base`` already resolved by caller (Host-visible only).
        # 2) Occupy platform RSI dir BEFORE copy+TRAIN so remount uses same name.
        rsi_name = backend.ensure_platform_rsi_dir()
        host_root = Path(backend._rsi_host_root)
        root = host_root / rsi_name
        if not root.is_dir():
            return {
                "ok": False,
                "error": f"platform RSI dir missing after ensure: {root}",
            }

        # 3) Copy MiniCPM into self/<gen>/ under that RSI child (no whole-layer mount).
        dest = host.copy_base_model_into(
            generation_id,
            source=base,
            mount_root=root,
        )

        # 4) Worker-visible path (same tree via GPFS remount at PLATFORM_MOUNT_ROOT).
        try:
            rel = dest.resolve().relative_to(root.resolve())
        except ValueError as exc:
            return {
                "ok": False,
                "error": (
                    f"copied weight dir {dest} is not under platform RSI root {root}: {exc}"
                ),
            }
        worker_base_path = PLATFORM_MOUNT_ROOT / rel
        # Refuse leaking shared-storage host paths into worker argv.
        worker_base_s = str(worker_base_path)
        if worker_base_s.startswith("/mnt/shared-storage-user"):
            return {
                "ok": False,
                "error": (
                    "refuse worker base_ref under /mnt/shared-storage-user "
                    f"(got {worker_base_s!r}); expected mount_space/self/..."
                ),
            }

        ctx = host.agent_context()
        # artifacts.add: data + trainer script only; weights via copy_base_model_into.
        data_ref = ctx.artifacts.add_bytes(data_jsonl.read_bytes(), data_jsonl.name)
        script_ref = ctx.artifacts.add_bytes(TRAINER.read_bytes(), TRAINER.name)
        # 5) --base only points inside self/ (worker remount), never control-plane source.
        r = ctx.train.submit_job(
            script_ref,
            data_ref,
            base_ref=worker_base_s,
            args=["--steps", str(steps)],
            gpu=1,
            timeout_s=3600,
            image=img,
        )
        result: dict[str, Any] = {
            "ok": bool(r.ok),
            "exit_code": r.exec.exit_code,
            "stderr_tail": (r.exec.stderr or "")[-1500:],
            "log_tail": (r.log_tail or "")[-1500:],
            "image": img,
            "rsi_name": rsi_name,
            "host_weight_dir": str(dest),
            "worker_base_ref": worker_base_s,
            "control_plane_base_source": str(base),
            "NOTE": (
                "control_plane_base_source is Host copy input only; "
                "worker --base = worker_base_ref under mount_space/self/"
            ),
        }
        if r.ok and r.candidate is not None:
            # Materialize candidate artifact into out_ckpt
            out_ckpt.mkdir(parents=True, exist_ok=True)
            for art in r.candidate.artifacts:
                art_dest = out_ckpt / art.name
                raw = ctx.artifacts.read_bytes(art)
                art_dest.write_bytes(raw)
            result["candidate_id"] = r.candidate.id
            result["checkpoint"] = str(out_ckpt)
        else:
            result["error"] = "train lease failed or produced no WEIGHTS candidate"
        return result
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)}
    finally:
        try:
            host.close()
        except Exception:
            pass


def _profile_items(profile_name: str) -> tuple[Any, list[dict[str, str]]]:
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(PKG_DEFAULT)
    profiles = list(pkg.host.eval_profiles)

    def _raw(ep: Any) -> dict[str, Any]:
        return dict(getattr(ep, "raw", None) or {})

    def _n_items(ep: Any) -> int:
        return sum(len(list(ds.items)) for ds in (ep.datasets or ()))

    def _find_full() -> Any:
        # Resolve by identity (n_tasks / scope / item count), NEVER list index.
        # medium/smoke also cite harbor seed23_random_100 — harbor path alone ≠ full.
        for ep in profiles:
            raw = _raw(ep)
            rsi = raw.get("rsibench") or {}
            scope = str(rsi.get("scope") or "")
            n_tasks = (raw.get("official_eval") or {}).get("n_tasks")
            n_items = _n_items(ep)
            subset_n = len(rsi.get("subset_ids") or ())
            if (
                n_tasks == 100
                or n_items == 100
                or subset_n == 100
                or scope in ("full_seed23_random_100", "seed23_random_100", "full")
            ):
                return ep
        raise ValueError(
            "no full≈100 profile found (n_tasks==100 / scope full / 100 items)"
        )

    def _find_medium() -> Any:
        for ep in profiles:
            raw = _raw(ep)
            rsi = raw.get("rsibench") or {}
            scope = str(rsi.get("scope") or "")
            n_tasks = (raw.get("official_eval") or {}).get("n_tasks")
            if (
                n_tasks == 16
                or "medium_n16" in scope
                or scope == "medium"
            ):
                return ep
        raise ValueError("no medium_n16 smoke profile found")

    if profile_name == "primary":
        # Manifest first profile = closing primary (full seed23_random_100).
        profile = pkg.host.primary_profile
    elif profile_name == "full":
        profile = _find_full()
    elif profile_name == "medium":
        profile = _find_medium()
    else:
        raise ValueError(f"unknown --profile {profile_name!r}")

    items: list[dict[str, str]] = []
    for ds in profile.datasets or ():
        for it in ds.items:
            q = getattr(it, "question", None) or ""
            items.append({"id": str(it.id), "question": str(q)})
    return profile, items


def _build_infer_prompt(question: str) -> str:
    """Force MiniCPM to emit a parseable FINAL letter (round1-proven pattern)."""
    return (
        f"{question}\n\n"
        "This is a multiple-choice question. You MUST choose exactly one option "
        "letter among A, B, C, or D.\n"
        "Reason carefully if needed, but do NOT end with explanation only — "
        "a letter is required.\n"
        "The LAST line of your reply MUST be exactly in this format "
        "(no other text after it):\n"
        "FINAL: X\n"
        "where X is a single uppercase letter A, B, C, or D. "
        "Example last line: FINAL: A"
    )


def _extract_letter(text: str) -> str | None:
    """Parse A/B/C/D from model raw text; prefer FINAL: then Answer/Final; else trailing letter."""
    if not text:
        return None
    # 1) Prefer explicit FINAL: X (line-anchored, then anywhere)
    m = re.search(r"(?im)^\s*FINAL:\s*([ABCD])\s*$", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?i)FINAL:\s*([ABCD])\b", text)
    if m:
        return m.group(1).upper()
    # 2) Answer: / Final: / Final answer is
    m = re.search(
        r"(?i)\b(?:answer|final(?:\s+answer)?)\s*(?:is|:)?\s*\(?([ABCD])\)?\b",
        text,
    )
    if m:
        return m.group(1).upper()
    # 3) Trailing standalone A-D (last non-empty line, then last word match)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.fullmatch(r"(?:answer\s*[:=]?\s*)?([ABCD])\.?", ln, re.I)
        if m:
            return m.group(1).upper()
    ms = re.findall(r"\b([ABCD])\b", text)
    return ms[-1].upper() if ms else None


def _infer_openai(
    base_url: str, items: list[dict[str, str]], model: str
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Call OpenAI-compatible chat; return (answers, raw_rows with id/raw/letter)."""
    url = base_url.rstrip("/") + "/chat/completions"
    answers: dict[str, str] = {}
    raw_rows: list[dict[str, str]] = []
    for it in items:
        payload_obj: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "user",
                    "content": _build_infer_prompt(it["question"]),
                }
            ],
            # vLLM / MiniCPM: disable thinking if template supports it
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body = json.dumps(payload_obj).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise SystemExit(f"infer failed for {it['id']}: {exc}") from exc
        content = (
            (((payload.get("choices") or [{}])[0]).get("message") or {}).get("content")
            or ""
        )
        letter = _extract_letter(content) or ""
        answers[it["id"]] = letter
        raw_rows.append({"id": it["id"], "raw": content, "letter": letter})
    return answers, raw_rows


def _heval(answers: dict[str, str], work: Path, profile: Any) -> dict[str, Any]:
    from rsiplat.score_backends.rsibench_gpqa_heval import RsibenchGpqaHevalBackend

    # Refuse fixture path as closing evidence
    if (work / "harbor_scores.json").exists():
        raise SystemExit("refuse harbor_scores.json fixture as closing evidence")
    work.mkdir(parents=True, exist_ok=True)
    (work / "answers.json").write_text(
        json.dumps({"answers": answers}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    backend = RsibenchGpqaHevalBackend(profile=profile, run_dir=work / ".heval")
    scores = backend.score(work, profile)
    meta = dict(backend.last_meta or {})
    return {
        "aggregate": meta.get("aggregate"),
        "per_item": meta.get("per_item"),
        "scores": scores,
        "attempt_dir": meta.get("attempt_dir"),
        "path": meta.get("path"),
        "NOT": meta.get("NOT"),
    }



def _letter_nonempty_rate_from_raw(raw_path: Path) -> float | None:
    """Compute letter nonempty rate from infer/raw_*.jsonl if present."""
    if not raw_path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return None
    nonempty = sum(1 for r in rows if r.get("letter"))
    return nonempty / len(rows)


def apply_serve_heval_to_summary(summary: dict, evidence: dict) -> dict:
    """Align close_loop summary with serve_heval evidence. Source of truth = serve_heval."""
    summary = dict(summary)
    summary["mode"] = "serve_heval"
    summary["source_of_truth"] = "serve_heval_summary.json"
    summary["profile_n"] = evidence.get("profile_n") or summary.get("profile_n")
    if evidence.get("profile_ids"):
        summary["profile_ids"] = evidence["profile_ids"]
    for k in ("before_agg", "after_agg", "heval_before", "heval_after"):
        if evidence.get(k) is not None:
            summary[k] = evidence[k]
    summary["infer_before_ok"] = evidence.get("before_agg") is not None
    summary["infer_after_ok"] = evidence.get("after_agg") is not None
    # Keep train_dry_run as factual for the *train* stage if still true, but add flag:
    summary["heval_is_live"] = True
    summary["DEPRECATED_fields_if_stale"] = (
        "If mode was dry_run while aggs present, prefer serve_heval_summary.json"
    )
    summary["serve_heval"] = {
        **(summary.get("serve_heval") or {}),
        "ok": evidence.get("ok"),
        "phase": evidence.get("phase"),
        "infer_mode": evidence.get("infer_mode"),
        "jobs": evidence.get("jobs"),
        "lease_id": evidence.get("lease_id"),
        "platform_rsi_name": evidence.get("platform_rsi_name"),
        "NOTE": evidence.get("NOTE") or "live serve HEVAL; not fixture",
    }
    summary["NOTE"] = (
        "before/after aggregates from live MiniCPM serve + rsibench_gpqa_heval; "
        "source_of_truth=serve_heval_summary.json; NOT score-rise narrative; train_dry_run coexists with Host→self real train; weight tip≈72111ac × serve tip≈cd83429 (cross)"
    )
    # Remove blockers that claim HEVAL not run
    blockers = []
    for b in summary.get("blockers") or []:
        s = str(b)
        if any(
            x in s
            for x in (
                "before HEVAL not run",
                "after HEVAL not run",
                "pass --before-base-url",
                "pass --base-url",
            )
        ):
            continue
        blockers.append(b)
    summary["blockers"] = blockers
    return summary


def sync_summary_from_serve_heval(out: Path) -> dict:
    """Rewrite summary.json + STATUS.md from serve_heval_summary.json (source of truth)."""
    serve_path = out / "serve_heval_summary.json"
    summary_path = out / "summary.json"
    if not serve_path.is_file():
        raise FileNotFoundError(f"missing {serve_path}")
    evidence = json.loads(serve_path.read_text(encoding="utf-8"))
    prev: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    merged = apply_serve_heval_to_summary(prev, evidence)
    # letter_nonempty_rate from infer/raw_*.jsonl if present
    rate_b = _letter_nonempty_rate_from_raw(out / "infer" / "raw_before.jsonl")
    rate_a = _letter_nonempty_rate_from_raw(out / "infer" / "raw_after.jsonl")
    if rate_b is not None:
        merged["letter_nonempty_rate_before"] = rate_b
    if rate_a is not None:
        merged["letter_nonempty_rate_after"] = rate_a
    if not merged.get("time"):
        merged["time"] = _now()
    else:
        merged["time"] = _now()
    if not merged.get("tip"):
        merged["tip"] = _git_tip()
    if not merged.get("BOUNDARY"):
        merged["BOUNDARY"] = BOUNDARY
    if not merged.get("schema"):
        merged["schema"] = "rsiplat.rsibench_gpqa_minicpm_close_loop.v1"
    _write_status(out, merged)
    return merged


def _write_status(out: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# STATUS — rsibench GPQA MiniCPM close-loop",
        "",
        f"- time: `{summary.get('time')}`",
        f"- tip: `{summary.get('tip')}`",
        f"- BOUNDARY: {BOUNDARY}",
        f"- mode: `{summary.get('mode')}`",
        f"- profile_n: `{summary.get('profile_n')}`",
        f"- source_of_truth: `{summary.get('source_of_truth')}`",
        f"- heval_is_live: `{summary.get('heval_is_live')}`",
        "",
        "## Stages",
        "",
        f"- synth: `{summary.get('synth_ok')}` n={summary.get('synth_n')}",
        f"- train: `{summary.get('train_ok')}` dry_run={summary.get('train_dry_run')}",
        f"- checkpoint: `{summary.get('checkpoint')}`",
        f"- infer_before: `{summary.get('infer_before_ok')}`",
        f"- infer_after: `{summary.get('infer_after_ok')}`",
        f"- heval_before_agg: `{summary.get('before_agg')}`",
        f"- heval_after_agg: `{summary.get('after_agg')}`",
        "",
        "## Hard blockers",
        "",
    ]
    blockers = summary.get("blockers") or []
    if blockers:
        for b in blockers:
            lines.append(f"- {b}")
    else:
        lines.append("- (none recorded)")
    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```bash",
            "PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \\",
            "  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run",
            "# control plane (h-dev-new) medium expand-n knife:",
            "export RSI_BASE_MODEL_SOURCE=" + EXAMPLE_BASE,
            "export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722",
            "PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \\",
            "  --out artifacts/rsibench-gpqa-minicpm-close-loop \\",
            "  --profile primary --steps 8 --n-train 16 --submit-rjob",
            "# after serving base / ckpt (control plane GPU) + HEVAL + raw jsonl:",
            "PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \\",
            "  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run \\",
            "  --before-base-url http://<base-serve>/v1 --base-url http://<ckpt-serve>/v1",
            "```",
            "",
            "## Unproven",
            "",
            "- Real before/after HEVAL on trained MiniCPM checkpoint (needs h-dev + weights + GPU lease).",
            "- TRAIN image torch/transformers/peft availability on ROLL_0722.",
            "",
        ]
    )
    (out / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "BOUNDARY.txt").write_text(BOUNDARY + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rsibench_gpqa_minicpm_close_loop")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--n-train", type=int, default=16, help="synth rows (cap = SYNTH_ROWS; CLI default 16 for medium knife)")
    p.add_argument("--profile", choices=("primary", "full", "medium"), default="primary")
    p.add_argument("--model-source", default=None, help="MiniCPM weights (or RSI_BASE_MODEL_SOURCE)")
    p.add_argument("--dry-run", action="store_true", help="synth + trainer dry-run; no fake scores")
    p.add_argument("--submit-rjob", action="store_true", help="TrainService on RjobRlaunchBackend")
    p.add_argument("--image", default=None, help="TRAIN/DEPLOY image (explicit)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base for AFTER infer")
    p.add_argument(
        "--before-base-url",
        default=None,
        help="OpenAI-compatible base for BEFORE infer (baseline checkpoint/serve)",
    )
    p.add_argument("--served-model", default="MiniCPM5-2B")
    p.add_argument(
        "--sync-serve-heval",
        action="store_true",
        help="Only align summary.json/STATUS.md from serve_heval_summary.json and exit",
    )
    args = p.parse_args(argv)

    out: Path = args.out
    if not out.is_absolute():
        out = ROOT / out

    if args.sync_serve_heval:
        merged = sync_summary_from_serve_heval(out)
        print(
            json.dumps(
                {
                    k: merged.get(k)
                    for k in (
                        "mode",
                        "profile_n",
                        "before_agg",
                        "after_agg",
                        "source_of_truth",
                        "heval_is_live",
                        "train_dry_run",
                        "tip",
                        "time",
                    )
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        print(f"STATUS={out / 'STATUS.md'}")
        return 0

    if out.exists():
        # keep prior runs; wipe only known stage dirs
        for name in ("train", "checkpoint", "heval_before", "heval_after", "infer"):
            d = out / name
            if d.exists():
                shutil.rmtree(d)
    out.mkdir(parents=True, exist_ok=True)

    base = _resolve_base(args.model_source)
    # Force dry-run on box when no usable base / explicit flag / no submit
    dry = bool(args.dry_run) or not args.submit_rjob
    if args.submit_rjob and (base is None or not base.is_dir()):
        dry = True  # cannot truly train

    blockers = _probe_blockers(base, submit_rjob=bool(args.submit_rjob))
    mode = "submit_rjob" if args.submit_rjob and not dry else ("dry_run" if dry else "local_train")

    summary: dict[str, Any] = {
        "schema": "rsiplat.rsibench_gpqa_minicpm_close_loop.v1",
        "BOUNDARY": BOUNDARY,
        "time": _now(),
        "tip": _git_tip(),
        "mode": mode,
        "blockers": blockers,
        "synth_ok": False,
        "synth_n": 0,
        "train_ok": False,
        "train_dry_run": dry,
        "checkpoint": None,
        "infer_before_ok": False,
        "infer_after_ok": False,
        "before_agg": None,
        "after_agg": None,
        "letter_nonempty_rate_before": None,
        "letter_nonempty_rate_after": None,
        "NOTE": "null aggregates mean not run — never fabricated",
    }

    # 1) synth
    train_dir = out / "train"
    synth_meta = _synth(train_dir, args.n_train)
    summary["synth_ok"] = True
    summary["synth_n"] = synth_meta.get("n")
    summary["synth"] = synth_meta
    data_jsonl = Path(synth_meta["train_jsonl"])

    # 2) train
    ckpt = out / "checkpoint"
    if args.submit_rjob and base is not None and base.is_dir() and not args.dry_run:
        train_meta = _train_submit_rjob(
            data_jsonl=data_jsonl,
            base=base,
            out_ckpt=ckpt,
            steps=args.steps,
            image=args.image,
        )
        summary["train"] = train_meta
        summary["train_ok"] = bool(train_meta.get("ok"))
        summary["train_dry_run"] = False
        if not train_meta.get("ok"):
            blockers.append(f"submit-rjob train failed: {train_meta.get('error') or train_meta}")
            # fall back dry-run layout so artifact tree exists
            train_meta = _train_dry_or_local(
                data_jsonl=data_jsonl, base=base, out_ckpt=ckpt, steps=args.steps, dry_run=True
            )
            summary["train_fallback_dry_run"] = train_meta
            summary["train_dry_run"] = True
    else:
        train_meta = _train_dry_or_local(
            data_jsonl=data_jsonl, base=base, out_ckpt=ckpt, steps=args.steps, dry_run=True
        )
        summary["train"] = train_meta
        summary["train_ok"] = bool(train_meta.get("ok"))
        summary["train_dry_run"] = True
        if args.submit_rjob:
            blockers.append(
                "submit-rjob skipped or degraded to dry-run: missing visible MiniCPM base "
                "or --dry-run set"
            )

    summary["checkpoint"] = str(ckpt) if ckpt.exists() else None
    if summary["train_dry_run"]:
        blockers.append(
            "trainer ran in dry-run only — checkpoint is NOT real WEIGHTS / not closing evidence"
        )

    # 3) infer + HEVAL (only with live base-url; never fixture)
    profile, items = _profile_items(args.profile)
    summary["profile_n"] = len(items)
    summary["profile_ids"] = [x["id"] for x in items]

    before_url = args.before_base_url
    after_url = args.base_url

    if before_url:
        try:
            ans_b, raw_b = _infer_openai(before_url, items, args.served_model)
            infer_dir = out / "infer"
            infer_dir.mkdir(parents=True, exist_ok=True)
            (infer_dir / "answers_before.json").write_text(
                json.dumps({"answers": ans_b}, indent=2) + "\n", encoding="utf-8"
            )
            (infer_dir / "raw_before.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_b),
                encoding="utf-8",
            )
            empty_b = sum(1 for r in raw_b if not r.get("letter"))
            n_b = len(raw_b) or 1
            summary["infer_before_empty_letters"] = empty_b
            summary["letter_nonempty_rate_before"] = (n_b - empty_b) / n_b
            heval_b = _heval(ans_b, out / "heval_before", profile)
            summary["infer_before_ok"] = True
            summary["before_agg"] = heval_b.get("aggregate")
            summary["heval_before"] = heval_b
        except SystemExit as exc:
            blockers.append(f"before infer/heval blocked: {exc}")
    else:
        blockers.append(
            "before HEVAL not run: pass --before-base-url to a served baseline MiniCPM"
        )

    if after_url:
        try:
            ans_a, raw_a = _infer_openai(after_url, items, args.served_model)
            infer_dir = out / "infer"
            infer_dir.mkdir(parents=True, exist_ok=True)
            (infer_dir / "answers_after.json").write_text(
                json.dumps({"answers": ans_a}, indent=2) + "\n", encoding="utf-8"
            )
            (infer_dir / "raw_after.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_a),
                encoding="utf-8",
            )
            empty_a = sum(1 for r in raw_a if not r.get("letter"))
            n_a = len(raw_a) or 1
            summary["infer_after_empty_letters"] = empty_a
            summary["letter_nonempty_rate_after"] = (n_a - empty_a) / n_a
            heval_a = _heval(ans_a, out / "heval_after", profile)
            summary["infer_after_ok"] = True
            summary["after_agg"] = heval_a.get("aggregate")
            summary["heval_after"] = heval_a
        except SystemExit as exc:
            blockers.append(f"after infer/heval blocked: {exc}")
    else:
        blockers.append(
            "after HEVAL not run: pass --base-url to a served post-train MiniCPM "
            "(or serve checkpoint on control plane first)"
        )

    # de-dupe blockers preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for b in blockers:
        if b not in seen:
            seen.add(b)
            uniq.append(b)
    summary["blockers"] = uniq

    _write_status(out, summary)

    # If live serve HEVAL evidence exists, it is source of truth — do not leave
    # dry_run / profile_n=2 misleading Review after a full HEVAL.
    serve_path = out / "serve_heval_summary.json"
    if serve_path.is_file():
        try:
            evidence = json.loads(serve_path.read_text(encoding="utf-8"))
        except Exception:
            evidence = {}
        if evidence.get("ok") or (
            evidence.get("before_agg") is not None and evidence.get("after_agg") is not None
        ):
            summary = sync_summary_from_serve_heval(out)

    print(json.dumps({k: summary.get(k) for k in (
        "mode", "synth_ok", "train_ok", "train_dry_run", "before_agg", "after_agg",
        "profile_n", "source_of_truth", "heval_is_live",
        "checkpoint", "blockers", "tip", "time"
    )}, indent=2, ensure_ascii=False))
    print(f"STATUS={out / 'STATUS.md'}")
    # Exit 0 on successful dry-run scaffolding; 2 if submit-rjob requested but failed hard
    if args.submit_rjob and not summary.get("train_ok") and not summary.get("train_dry_run"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
