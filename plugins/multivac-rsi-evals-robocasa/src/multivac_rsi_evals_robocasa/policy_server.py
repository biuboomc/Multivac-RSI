"""The policy process of a RoboCasa365 evaluation: the frozen smolvla and the candidate harness.

Started by ``unit_eval.py`` inside the unit. It listens on a Unix socket; each
simulator worker connects once and then sends, per episode, ``("reset",
instruction)`` followed by one ``("act", observation)`` per control step. For
each episode a fresh ``Harness`` is built from the candidate's ``harness.py``
and answers every observation with a 12-dim action.

The harness reaches the frozen policy only through ``FrozenPolicy.predict_chunk``,
which batches concurrent requests from all simulator workers into one forward
pass on the GPU. The harness never receives a simulator handle, a reward or a
success signal.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from multiprocessing.connection import Listener

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


class FrozenPolicy:
    """smolvla_robocasa, loaded once, shared by every harness instance; requests are batched."""

    def __init__(self, checkpoint: str, vlm_config: str, device: str, window_s: float, max_batch: int):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.processor.factory import load_pretrained_policy_processors

        config = PreTrainedConfig.from_pretrained(checkpoint)
        # The checkpoint carries every weight the policy uses; the VLM backbone's
        # own weights are not loaded, only its config, tokenizer and processor.
        config.vlm_model_name = vlm_config
        config.load_vlm_weights = False
        config.device = device
        self.torch = torch
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config)
        self.policy.to(device)
        self.policy.eval()
        self.preprocessor, self.postprocessor = load_pretrained_policy_processors(
            checkpoint,
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": vlm_config},
                                    "device_processor": {"device": device}},
        )
        self.device = device
        self.chunk_size = int(config.chunk_size)
        self.window_s = window_s
        self.max_batch = max_batch
        self._lock = threading.Condition()
        self._pending: list[dict] = []
        self.calls = 0
        self.batches = 0
        self.batch_sizes: dict[int, int] = {}
        threading.Thread(target=self._serve, daemon=True).start()

    def predict_chunk(self, images: dict, state, instruction: str):
        """One action chunk (chunk_size x 12, unnormalised numpy) for one observation."""
        request = {"images": images, "state": state, "instruction": str(instruction), "done": threading.Event()}
        with self._lock:
            self._pending.append(request)
            self._lock.notify_all()
        request["done"].wait()
        if "error" in request:
            raise RuntimeError(request["error"])
        return request["chunk"]

    def _serve(self) -> None:
        while True:
            with self._lock:
                while not self._pending:
                    self._lock.wait()
                first = time.monotonic()
                while len(self._pending) < self.max_batch and time.monotonic() - first < self.window_s:
                    self._lock.wait(timeout=self.window_s / 4)
                batch, self._pending = self._pending[: self.max_batch], self._pending[self.max_batch:]
            try:
                chunks = self._forward(batch)
                for request, chunk in zip(batch, chunks):
                    request["chunk"] = chunk
            except Exception as error:  # noqa: BLE001 -- every waiting harness sees the fault
                for request in batch:
                    request["error"] = repr(error)[:300]
                traceback.print_exc()
            for request in batch:
                request["done"].set()

    def _forward(self, batch: list[dict]):
        import numpy as np
        torch = self.torch
        observation = {}
        for camera in CAMERAS:
            stacked = np.stack([np.asarray(r["images"][camera], dtype=np.uint8) for r in batch])
            tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous().float() / 255.0
            observation["observation.images." + camera] = tensor
        observation["observation.state"] = torch.from_numpy(
            np.stack([np.asarray(r["state"], dtype=np.float32) for r in batch]))
        observation["task"] = [r["instruction"] for r in batch]
        observation = self.preprocessor(observation)
        with torch.inference_mode():
            normalized = self.policy.predict_action_chunk(observation)
        size, steps, dims = normalized.shape
        actions = self.postprocessor(normalized.reshape(size * steps, dims).float().cpu())
        actions = actions.reshape(size, steps, -1).float().cpu().numpy()
        self.calls += size
        self.batches += 1
        self.batch_sizes[size] = self.batch_sizes.get(size, 0) + 1
        return [actions[i] for i in range(size)]


def load_harness(directory: str):
    path = Path(directory) / "harness.py"
    spec = importlib.util.spec_from_file_location("candidate_harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_harness"] = module
    spec.loader.exec_module(module)
    config_path = Path(directory) / "harness.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    return module.Harness, config


def serve_connection(connection, policy: FrozenPolicy, harness_class, config: dict) -> None:
    import numpy as np
    harness = None
    while True:
        try:
            kind, payload = connection.recv()
        except (EOFError, OSError):
            return
        if kind == "hello":
            continue
        if kind == "bye":
            return
        try:
            if kind == "reset":
                harness = harness_class(policy, dict(config))
                harness.reset(str(payload))
                connection.send(("ok", None))
            elif kind == "act":
                if harness is None:
                    raise RuntimeError("act before reset")
                action = np.asarray(harness.act(payload), dtype=np.float64).reshape(-1)
                connection.send(("action", action))
            else:
                connection.send(("error", "unknown message " + str(kind)))
        except Exception as error:  # noqa: BLE001 -- the simulator worker ends that episode
            connection.send(("error", (type(error).__name__ + ": " + str(error))[:300]))


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    home = Path(spec["home"])
    home.mkdir(parents=True, exist_ok=True)
    if spec.get("drop_to") is not None:
        try:
            os.chown(home, spec["drop_to"], spec["drop_to"])
        except PermissionError as error:
            raise SystemExit("policy home %s cannot be handed to uid %s (%s); it must be on a local "
                             "filesystem" % (home, spec["drop_to"], error)) from None
        os.setgroups([])
        os.setgid(spec["drop_to"])
        os.setuid(spec["drop_to"])
    for key, value in {"HOME": str(home), "HF_HOME": str(home / "hf"), "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
        os.environ[key] = value
    started = time.monotonic()
    harness_class, config = load_harness(spec["harness"])
    policy = FrozenPolicy(spec["checkpoint"], spec["vlm_config"], spec.get("device", "cuda"),
                          float(spec.get("batch_window_ms", 20)) / 1000.0, int(spec["workers"]))
    print(json.dumps({"event": "ready", "uid": os.getuid(), "load_s": round(time.monotonic() - started, 1)}),
          flush=True)
    listener = Listener(spec["socket"], family="AF_UNIX", authkey=bytes.fromhex(spec["authkey"]))
    os.chmod(spec["socket"], 0o777)
    threads = []
    for _ in range(int(spec["workers"])):
        connection = listener.accept()
        thread = threading.Thread(target=serve_connection, args=(connection, policy, harness_class, config),
                                  daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    print(json.dumps({"event": "done", "policy_calls": policy.calls, "batches": policy.batches,
                      "batch_sizes": policy.batch_sizes}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
