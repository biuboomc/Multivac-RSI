"""Layer 2: Train-split data collection and online RL (PPO/GRPO/Flow-GRPO) rollout interface.

SECURITY INVARIANT:
  Collection is strictly restricted to ``ALLOWED_COLLECTION_SPLITS = ("train",)``.
  Requesting ``dev``, ``validation``, or ``test`` raises ``PermissionError`` so RSI Agents
  and training scripts can freely interact with and collect trajectories from training
  worlds without ever accessing held-out evaluation splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from .env_api import (
    LoadedPolicy,
    SpatialRTEnv,
    SpatialRTIsaacLabEnv,
    SpatialRTNav3DEnv,
    split_seed,
)
from .safety import assert_pure_compute_environment

ALLOWED_COLLECTION_SPLITS: frozenset[str] = frozenset({"train"})


class SpatialRTDataCollector:
    """Interactive trajectory & online RL group-rollout collector (strictly train-split only)."""

    def __init__(self, env: SpatialRTEnv, *, split: str = "train") -> None:
        if split not in ALLOWED_COLLECTION_SPLITS:
            raise PermissionError(
                f"Data collection is forbidden on held-out split {split!r}; "
                f"allowed splits: {sorted(ALLOWED_COLLECTION_SPLITS)}"
            )
        self.env = env
        self.split = split

    def collect_episodes(
        self,
        policy: Any,
        *,
        num_episodes: int = 128,
        out_dir: str | Path,
        save_frames: bool = False,
        filter_mode: str = "all",
        counterfactual_ratio: float = 0.3,
        seed_start: int = 0,
    ) -> dict[str, Any]:
        """Run batched pure-CUDA rollouts on train split and export SFT/DAgger/diagnostic datasets."""
        import torch

        if filter_mode not in ("all", "success_only", "failures_only"):
            raise ValueError("filter_mode must be all, success_only, or failures_only")

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        frames_dir = out / "frames"
        if save_frames:
            frames_dir.mkdir(parents=True, exist_ok=True)

        episodes_path = out / "episodes.jsonl"
        n_batch = self.env.num_envs
        total_collected = 0
        total_saved = 0
        total_steps = 0
        successes = 0
        t0 = time.perf_counter()

        with episodes_path.open("w", encoding="utf-8") as fh:
            batch_idx = 0
            while total_collected < num_episodes:
                take = min(n_batch, num_episodes - total_collected)
                seeds = [split_seed(self.split, seed_start + total_collected + i) for i in range(n_batch)]
                cf = (batch_idx % 2 == 1) and (counterfactual_ratio > 0.0)
                obs = self.env.reset(seeds=seeds, counterfactual=cf)
                if hasattr(policy, "reset"):
                    policy.reset({"split": self.split, "track": self.env.track, "counterfactual": cf, "seeds": seeds})

                ep_actions: list[np.ndarray] = []
                ep_rewards: list[np.ndarray] = []
                ep_frames: list[np.ndarray] = []

                last_info: Mapping[str, Any] = {}
                for _ in range(self.env.horizon):
                    act = policy.act(obs)
                    obs, rew, done, info = self.env.step(act)
                    last_info = info
                    total_steps += n_batch
                    ep_actions.append(torch.as_tensor(act).detach().cpu().numpy()[:take])
                    ep_rewards.append(torch.as_tensor(rew).detach().cpu().numpy()[:take])
                    if save_frames:
                        key = "rgbd" if "rgbd" in obs else "rgbd_agentview"
                        ep_frames.append(obs[key][:take].detach().cpu().numpy())
                    if bool(torch.all(done)):
                        break

                succ_arr = last_info["success"].detach().cpu().numpy()[:take]
                coll_arr = last_info.get("collision")
                coll_np = coll_arr.detach().cpu().numpy()[:take] if coll_arr is not None else np.zeros(take, dtype=bool)
                spl_arr = last_info.get("spl")
                spl_np = spl_arr.detach().cpu().numpy()[:take] if spl_arr is not None else succ_arr.astype(np.float32)

                act_stack = np.stack(ep_actions, axis=1)  # [take, T, A]
                rew_stack = np.stack(ep_rewards, axis=1)  # [take, T]
                frame_stack = np.stack(ep_frames, axis=1) if save_frames and ep_frames else None

                for i in range(take):
                    ep_id = total_collected + i
                    ok = bool(succ_arr[i])
                    if ok:
                        successes += 1
                    if filter_mode == "success_only" and not ok:
                        continue
                    if filter_mode == "failures_only" and ok:
                        continue
                    rec: dict[str, Any] = {
                        "episode_id": ep_id,
                        "split": self.split,
                        "track": self.env.track,
                        "seed": seeds[i],
                        "counterfactual": cf,
                        "success": ok,
                        "collision": bool(coll_np[i]),
                        "spl": float(spl_np[i]),
                        "total_reward": float(rew_stack[i].sum()),
                        "steps": int(act_stack.shape[1]),
                        "actions": act_stack[i].tolist(),
                    }
                    if frame_stack is not None:
                        fpath = frames_dir / f"ep_{ep_id:05d}.npz"
                        np.savez_compressed(fpath, rgbd=frame_stack[i], actions=act_stack[i], rewards=rew_stack[i])
                        rec["frames_file"] = str(fpath.relative_to(out))
                    fh.write(json.dumps(rec) + "\n")
                    total_saved += 1

                total_collected += take
                batch_idx += 1

        if hasattr(self.env, "_torch") and self.env._torch.cuda.is_available():
            self.env._torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        manifest = {
            "schema_version": "multivac_rsi.spatialrt_collection.v1",
            "split": self.split,
            "track": self.env.track,
            "num_episodes_run": total_collected,
            "num_episodes_saved": total_saved,
            "filter_mode": filter_mode,
            "success_rate": successes / max(total_collected, 1),
            "fps": total_steps / elapsed,
            "wall_s": round(elapsed, 3),
            "episodes_file": str(episodes_path),
            "pure_compute": assert_pure_compute_environment(),
        }
        (out / "collection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def collect_group_rollout(
        self,
        policy: Any,
        *,
        num_prompts: int = 32,
        group_size: int = 8,
        exploration_std: float = 0.08,
        counterfactual: bool = False,
        seed_start: int = 0,
    ) -> dict[str, Any]:
        """Zero-copy GPU Tensor group rollout for online RL (GRPO / Flow-GRPO / PPO)."""
        import torch

        needed = num_prompts * group_size
        if needed != self.env.num_envs:
            raise ValueError(
                f"num_prompts*group_size ({needed}) must match env.num_envs ({self.env.num_envs})"
            )
        # Every group of G environments shares the exact same prompt seed for variance-reduced advantages
        seeds = [
            split_seed(self.split, seed_start + p_idx)
            for p_idx in range(num_prompts)
            for _ in range(group_size)
        ]
        t0 = time.perf_counter()
        obs = self.env.reset(seeds=seeds, counterfactual=counterfactual)
        if hasattr(policy, "reset"):
            policy.reset({"split": self.split, "track": self.env.track, "counterfactual": counterfactual, "seeds": seeds})

        actions_seq = []
        rewards_seq = []
        last_info: Mapping[str, Any] = {}
        for _ in range(self.env.horizon):
            base_act = torch.as_tensor(policy.act(obs), dtype=torch.float32, device=self.env.device)
            if exploration_std > 0.0:
                noise = torch.randn_like(base_act) * float(exploration_std)
                act = base_act + noise
            else:
                act = base_act
            obs, rew, done, info = self.env.step(act)
            last_info = info
            actions_seq.append(act)
            rewards_seq.append(rew)
            if bool(torch.all(done)):
                break

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)

        actions_t = torch.stack(actions_seq, dim=1)  # [P*G, T, A]
        rewards_t = torch.stack(rewards_seq, dim=1)  # [P*G, T]
        returns_t = rewards_t.sum(dim=-1)  # [P*G]
        grouped = returns_t.view(num_prompts, group_size)
        mean = grouped.mean(dim=-1, keepdim=True)
        std = grouped.std(dim=-1, keepdim=True).clamp(min=1e-6)
        advantages = ((grouped - mean) / std).reshape(-1)
        success = last_info["success"]

        return {
            "split": self.split,
            "track": self.env.track,
            "num_prompts": num_prompts,
            "group_size": group_size,
            "actions": actions_t,
            "rewards": rewards_t,
            "returns": returns_t,
            "group_advantages": advantages,
            "success": success,
            "success_rate": float(success.float().mean().item()),
            "mean_return": float(returns_t.mean().item()),
            "advantage_std": float(advantages.std().item()),
            "fps": float((needed * actions_t.shape[1]) / elapsed),
            "wall_s": round(elapsed, 3),
            "pure_compute": assert_pure_compute_environment(),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect train-split trajectories or online RL group rollouts via pure-CUDA SpatialRT.")
    parser.add_argument("--track", choices=("nav3d", "isaaclab"), required=True)
    parser.add_argument("--policy", required=True, help="Path to candidate harness dir or policy.pt")
    parser.add_argument("--out", required=True, help="Output directory for collected dataset / summary")
    parser.add_argument("--split", default="train", help="Must be train (held-out splits are refused)")
    parser.add_argument("--mode", choices=("offline", "grpo"), default="offline")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--filter", dest="filter_mode", choices=("all", "success_only", "failures_only"), default="all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    env_cls = SpatialRTNav3DEnv if args.track == "nav3d" else SpatialRTIsaacLabEnv
    env = env_cls(num_envs=args.num_envs, device=args.device)
    try:
        collector = SpatialRTDataCollector(env, split=args.split)
        policy = LoadedPolicy(args.policy, device=args.device)
        if args.mode == "offline":
            receipt = collector.collect_episodes(
                policy,
                num_episodes=args.episodes,
                out_dir=args.out,
                save_frames=args.save_frames,
                filter_mode=args.filter_mode,
            )
        else:
            num_prompts = max(1, args.num_envs // args.group_size)
            res = collector.collect_group_rollout(
                policy,
                num_prompts=num_prompts,
                group_size=args.group_size,
            )
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            receipt = {k: v for k, v in res.items() if not hasattr(v, "shape")}
            (out / "grpo_rollout_summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
