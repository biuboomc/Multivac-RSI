"""The architecture a configured base model declares, frozen into evaluation protocols.

Tasks that require candidates to keep the base model's architecture read it
from the configured model rather than naming a model family in code.
"""
from __future__ import annotations

import json
from pathlib import Path


def declared_architecture(model_dir) -> dict:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    architectures, model_type = config.get("architectures"), config.get("model_type")
    if (not isinstance(architectures, list) or not architectures
            or any(not isinstance(name, str) or not name for name in architectures)
            or not isinstance(model_type, str) or not model_type):
        raise ValueError("configured base model must declare its architectures and model_type")
    return {"architectures": list(architectures), "model_type": model_type}
