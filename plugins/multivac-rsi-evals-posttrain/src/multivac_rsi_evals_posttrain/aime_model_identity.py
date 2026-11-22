"""Safe local model identity for the AIME task binding."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_manifest(root):
    root = Path(root)
    manifest = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("model/asset files cannot contain symlinks")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            manifest[path.relative_to(root).as_posix()] = digest.hexdigest()
    return manifest


def require_configured_model(root, architecture):
    """Candidate is weights/metadata, never evaluator-side executable code.

    ``architecture`` is the configured base model's declared architectures and
    model_type, frozen into the evaluation protocol.
    """
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    tokenizer = json.loads((root / "tokenizer_config.json").read_text())
    if (not isinstance(architecture, dict)
            or {"architectures": config.get("architectures"), "model_type": config.get("model_type")} != architecture):
        raise ValueError("AIME candidate architecture differs from the configured base model")
    if config.get("auto_map") or tokenizer.get("auto_map"):
        raise ValueError("AIME weights may not install custom executable model/tokenizer code")
    if any(path.suffix in {".py", ".pyc", ".so", ".bin", ".pkl", ".pickle"} for path in root.rglob("*")):
        raise ValueError("AIME binding accepts safe full weights without executable or pickle assets")
    weights = list(root.glob("*.safetensors"))
    if not weights or any(path.name.startswith("adapter_") for path in weights):
        raise ValueError("AIME binding requires merged full safetensors weights")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapped = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapped, dict) or not mapped:
            raise ValueError("invalid full-model shard index")
        for value in mapped.values():
            if not isinstance(value, str) or Path(value).name != value or not value.endswith(".safetensors") or not (root / value).is_file():
                raise ValueError("model shard index escapes the model or omits weights")
    return file_manifest(root)
