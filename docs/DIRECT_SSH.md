# Agent Direct SSH (`direct_ssh`)

The default interaction mode is a Host-mediated `Session`: each command runs individually, passes through `command_denylist` and per-command auditing, and provides no persistent shell, PTY, or `scp`. `direct_ssh` is an alternative mode enabled per role: the Agent logs directly into the unit's own `sshd` using standard `ssh`/`scp`/`sftp`/`rsync`, without per-command interception inside the session.

## Prerequisites

- Role policy in the task specification: `direct_ssh: true` (requires `allow_session: true` on the same role).
  Disabled by default; when disabled, `TaskSpec.to_dict()` omits this field so existing specifications and their digests remain unchanged.
  For a single run, it can be enabled in the run configuration under `task_setup.options.overrides.roles.<role>`;
  see [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md).
- The backend declares `Capabilities.direct_ssh` and implements `DirectSshBackend`
  (`ssh_grant`, `ssh_revoke`, `open_ssh_tunnel`).
  - `rjob`: site configuration key `rjob_direct_ssh_port` (the port of `sshd` inside the unit, started via `--enable-sshd`).
    When unset, the capability is not declared and the gateway rejects requests (`capability`). There is no site default;
    set it in the local site configuration (`$XDG_CONFIG_HOME/multivac-rsi/site.json`, uncommitted and outside any checkout)—typically `22` on the H cluster.
  - `local`, `docker`, and mock: do not declare this capability.

- The worker image running the Agent must contain `ssh` and `ssh-keygen` (`rsync` is optional). `agent-runner` images built directly on `python:3.12-slim`
  do not include them, causing `multivac-rsi ssh` to fail with `No such file or directory`; use
  `docker/agent-runner/Dockerfile.tools` to add `openssh-client` and `rsync` on top of a pinned image
  (example configurations point via `values.agent_runner_image` in site configuration to
  `rsiplat-agent-runner@sha256:14705c4c…` derived in this way: `:full` already bundles the binaries for all five engines, including `claude`,
  and this layer adds only `openssh-client` and `rsync`, so `ssh`, `ssh-keygen`, and `rsync` are all present).

## Usage

```bash
multivac-rsi ssh <lease_id>                 # Interactive login
multivac-rsi ssh <lease_id> -- nvidia-smi   # Single command
multivac-rsi ssh <lease_id> --setup-only    # Print ssh config path for scp / rsync -e "ssh -F <config>"
multivac-rsi ssh <lease_id> --regrant       # Request a fresh grant after a Host restart
```

`multivac-rsi ssh` generates an ed25519 key pair under `$MULTIVAC_RSI_SSH_DIR` (default `~/.multivac-rsi/ssh`) `/<lease_id>/`,
submits only the public key to the Host via `lease.ssh_grant`, and writes a `Host rsi-<lease_id>`
configuration entry whose `ProxyCommand` invokes `multivac-rsi ssh-proxy`.

## Transport Path and Credentials

```
Agent ssh ──ProxyCommand── AgentGate(lease.ssh_tunnel) ──Host── adapter's own ssh ──relay── unit sshd
```

- The private key remains strictly on the Agent side; the Host sees only the public key and normalizes it to `<type> <base64>` (stripping options and comments).
- The Host-to-unit hop continues to use the adapter's own credentials (for `rjob`, the cluster gateway key), which can log into every pod belonging to that user
  and are therefore never handed to the Agent. Inside the unit, the relay connects to `127.0.0.1:<port>` using Python: it prefers
  `worker_python_by_image` / `worker_python` configured for that image, falling back to `python3` resolved by the unit's login shell
  (non-login `ssh` commands have a minimal `PATH`, whereas Python in `agent-runner` images lives under `/usr/local/bin`).
  The entire relay command is shell-quoted via `shlex` and passed to `ssh` as a single remote command.
- Live-cluster smoke test: `scripts/e2e_real_rjob_direct_ssh_smoke.py --site <site> --out <new_dir> [--image <image>]`
  (`gpu=0`, no mounts): generates a lease key, executes a command over `ssh`, round-trips a 1 MB file via `scp` verifying its SHA256 digest, checks
  the command log recorded under `ssh_revoke` in the ledger after release, and verifies that `ssh` is no longer usable once released.
- `authorized_keys` line inside the unit:
  `command="/bin/sh $HOME/.ssh/multivac-rsi/record <grant>",pty,no-agent-forwarding,no-X11-forwarding <key> multivac-rsi:<grant>`.
  Port forwarding is permitted (the unit's own network policy still applies).
- Only grants currently held by the Host can open a tunnel, and the Agent has no alternative network path to reach the unit's `sshd`;
  any public key left inside a unit after a Host restart is therefore unusable, and disappears when the unit is destroyed.
- Each lease allows at most 4 grants and 16 concurrent connections.

## Audit Records

- Host-side ledger (`session_cmd`): `ssh_grant` (public-key SHA256), `ssh_connection` for each connection
  (byte counts and duration), and `ssh_revoke` (SHA256 of the full unit-side log plus its trailing 1 MiB).
  The Agent cannot alter any of these records.
- Unit-side log: the forced command appends each command to `~/.ssh/multivac-rsi/<grant>.log`, while interactive sessions are recorded via `script`
  to `<grant>.tty`; on revocation, both files are retrieved and deleted. Because the Agent runs as `root` inside the unit, this log can be modified
  and serves for reference only.
- Idle GPU reclamation: when the backend does not measure GPU idleness directly, idle elapsed time is computed from whichever occurred more recently—`Session` activity or tunnel byte activity.

## Lifecycle

On `release`, `kill`, or timeout: the Host first closes the `Session` and all open tunnels, then revokes each grant one by one (retrieving its unit-side log), and finally destroys
the unit. Device records store one `compute.ssh_grant` and one `compute.ssh_revoke` event per grant; raw byte streams are not logged.
