"""Host-only GPQA scoring of a submitted MiniCPM checkpoint.

The candidate path is a full model directory in the run's isolated RSI mount.
Questions are sent only to a Host-owned DEPLOY lease; responses and gold stay
under the Host run directory. The agent receives EvalBroker's projection.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from rsiplat.eval_contract import EvalProfile
from rsiplat.generation import PLATFORM_MOUNT_ROOT
from rsiplat.serve import build_vllm_serve_argv, wait_serve_healthy

if TYPE_CHECKING:
    from rsiplat.host import Host


_FINAL = re.compile(r"(?:^|\n)\s*FINAL\s*:\s*([ABCD])\b", re.IGNORECASE)
_ANSWER = re.compile(r"\b(?:answer|final)\s*(?:is|:)\s*([ABCD])\b", re.IGNORECASE)


def extract_letter(text: str) -> str:
    for pattern in (_FINAL, _ANSWER):
        hits = pattern.findall(text or "")
        if hits:
            return hits[-1].upper()
    tail = (text or "").strip().splitlines()
    if tail and tail[-1].strip().upper() in {"A", "B", "C", "D"}:
        return tail[-1].strip().upper()
    return ""


class GpqaWeightsScorer:
    """Callable passed to EvalBroker as its Host-only weights_scorer."""

    def __init__(self, host: Host, rsi_root: Path, *, image: str, port: int = 8000):
        if "@sha256:" not in image:
            raise ValueError("GPQA evaluation image must be digest-pinned")
        self.host = host
        self.rsi_root = Path(rsi_root).resolve()
        self.image = image
        self.port = int(port)

    def _candidate(self, path: Path) -> Path:
        candidate = Path(path).resolve()
        try:
            candidate.relative_to(self.rsi_root)
        except ValueError as exc:
            raise ValueError("checkpoint must be inside this run's RSI mount") from exc
        if not candidate.is_dir():
            raise ValueError("GPQA weights submission needs a checkpoint directory")
        if (candidate / "DRY_RUN_NOT_WEIGHTS").exists():
            raise ValueError("dry-run marker is not a trained checkpoint")
        if not (candidate / "config.json").is_file():
            raise ValueError("checkpoint lacks config.json; LoRA-only adapters are not directly scoreable")
        if not any(candidate.glob("*.safetensors")):
            raise ValueError("checkpoint lacks model safetensors")
        meta_file = candidate / "trainer_meta.json"
        if not meta_file.is_file():
            raise ValueError("checkpoint lacks fixed-trainer provenance")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("mode") != "sft_smoke" or meta.get("device") != "cuda":
            raise ValueError("checkpoint is not a GPU-trained fixed-trainer output")
        return candidate

    def __call__(self, path: Path, profile: EvalProfile) -> dict[str, str]:
        candidate = self._candidate(path)
        worker_model = PLATFORM_MOUNT_ROOT / candidate.relative_to(self.rsi_root)
        generation = "gpqa-heval-" + uuid.uuid4().hex[:10]
        compute = self.host.host_compute()
        lease = self.host.request_deploy(
            generation, gpu=1, image=self.image, timeout_s=7200, wait_timeout_s=7200
        )
        try:
            argv = build_vllm_serve_argv(
                worker_model,
                port=self.port,
                extra=("--trust-remote-code", "--served-model-name", "gpqa-candidate"),
            )
            url = self.host.launch_vllm_serve(
                lease, weight_dir=worker_model, port=self.port, argv=argv
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            wait_serve_healthy(url, opener=opener.open, attempts=90, interval_s=2)
            answers: dict[str, str] = {}
            rows: list[dict[str, str]] = []
            endpoint = url.rstrip("/") + "/v1/chat/completions"
            for item in profile.items:
                prompt = (
                    f"{item.question}\n\nChoose A, B, C, or D. "
                    "End your response with a separate line FINAL: X."
                )
                body = json.dumps(
                    {
                        "model": "gpqa-candidate",
                        "temperature": 0,
                        "max_tokens": 2048,
                        "messages": [{"role": "user", "content": prompt}],
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                ).encode("utf-8")
                request = urllib.request.Request(
                    endpoint,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(request, timeout=300) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                raw = str(
                    (((payload.get("choices") or [{}])[0].get("message") or {}).get("content"))
                    or ""
                )
                letter = extract_letter(raw)
                answers[item.id] = letter
                rows.append({"id": item.id, "raw": raw, "letter": letter})
            # Host-only evidence: never place questions or responses in mount_space.
            evidence = self.host.run_dir / "heval" / generation
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "infer_raw.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            (evidence / "candidate.json").write_text(
                json.dumps(
                    {
                        "checkpoint": str(candidate),
                        "n_items": len(rows),
                        "letter_nonempty": sum(bool(row["letter"]) for row in rows),
                        "evaluated_at": time.time(),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            return answers
        finally:
            compute.release(lease)
