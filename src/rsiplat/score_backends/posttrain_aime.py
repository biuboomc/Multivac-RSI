"""Host-owned PostTrainBench AIME2025 final_model scorer binding."""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Mapping, Any
import json, hashlib
class GodelProtocolError(ValueError):
    pass

class PostTrainAimeBackend:
    name = "posttrain_aime2025"
    def __init__(self, *, runner: Callable[[Path, Any], Mapping[str, Mapping[str, float]]] | None = None, **_kw):
        self.runner = runner
        self.last_meta: dict[str, Any] = {}
    @staticmethod
    def validate_final_model(path: Path) -> str:
        path=Path(path).resolve()
        if path.name != "final_model" or not path.is_dir(): raise GodelProtocolError("submission must be a directory named final_model")
        config=path/"config.json"
        if not config.is_file(): raise GodelProtocolError("final_model lacks config.json")
        raw=json.loads(config.read_text(encoding="utf-8"))
        if not isinstance(raw,dict) or not raw.get("architectures"): raise GodelProtocolError("invalid HuggingFace config")
        weights=list(path.glob("*.safetensors"))+list(path.glob("*.bin"))
        if not weights: raise GodelProtocolError("final_model has no weight files")
        digest=hashlib.sha256()
        for weight in sorted(weights): digest.update(weight.name.encode()); digest.update(weight.read_bytes())
        return digest.hexdigest()
    def score(self, workroot: Path, profile): raise GodelProtocolError("PostTrain AIME requires explicit Host final_model runner; no answer fallback")
    def score_final_model(self, final_model: Path, profile):
        digest=self.validate_final_model(final_model)
        if self.runner is None: raise GodelProtocolError("PostTrain AIME Host runner is not bound")
        result=dict(self.runner(Path(final_model),profile))
        self.last_meta={"weight_fingerprint": digest, "final_model": str(Path(final_model).resolve())}
        return result
