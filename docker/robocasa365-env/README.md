# robocasa365-env

The evaluation-unit image for RoboCasa365 (C7) on the `rjob-gpu-render`
device, plus the unit-side step-1 render smoke. The task package
(`examples/task_packages/robocasa365_harness`) will hold the evaluation loop
once it exists; these two files move into it then.

- `Dockerfile`, `requirements.txt`, `10_nvidia.json`: Python 3.12, MuJoCo
  3.3.1, LeRobot 0.7.0 with SmolVLA, EGL libraries and the NVIDIA EGL vendor
  entry. Upstream robocasa/robosuite code is not baked in. The site profile
  names the pushed image by digest as `robocasa_env_image`.
- `render_smoke.py`: runs one atomic kitchen with random actions and renders
  the three 256x256 policy cameras through EGL. It writes a PNG and an mp4,
  decodes the mp4 back, and calls `_check_success`. No policy, no model.

Upstream code, kitchen assets and the frozen policy live under
`{site:rsi_root}/source/sources/robocasa365/`, one directory per item, each
with `SOURCE.md` and `SHA256SUMS`. The unit mounts that directory read-only
through the device's `host_data_dirs`.
