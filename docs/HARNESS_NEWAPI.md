## Unified max tokens

`RSI_MAX_TOKENS` default **65536** (64k). Overrides: `DSH_MAX_TOKENS`, `RSI_PI_MAX_TOKENS`.
Gemini models are clamped to **65536** (API upper bound exclusive 65537).

# Harness × NewAPI (`gemini-3.8-flash`)

Gateway: OpenAI-compatible NewAPI (`OPENAI_BASE_URL=http://…:3888/v1`, `OPENAI_API_KEY=…`).
For direct NewAPI from `:full` containers, set `RSI_DISABLE_PROXY=1` (baked mihomo can break auth).

## Matrix (control-host `:full`)

| Harness | Status | How |
|--------|--------|-----|
| `opencode` | OK | `RSI_OPENCODE_MODEL=newapi/gemini-3.8-flash` + writable `XDG_CONFIG` openai-compatible provider |
| `codex` | OK | `CODEX_HOME` config with `[model_providers.newapi]` `env_key=OPENAI_API_KEY` `wire_api=responses` (commit `37c0886`) |
| `dsh` | OK when wired | provider **`deepseek-official`** (default) + `DEEPSEEK_BASE_URL`/`OPENAI_BASE_URL` + API key; set **`DSH_MAX_TOKENS≤8192`** (default 8192 when base_url set). **Do not** set `DSH_PROVIDER=openai` (no adapter). Gemini rejects `maxOutputTokens=256000`. |
| `pi` | OK when vendored | `~/.pi/agent/models.json` with `api=openai-completions` + `baseUrl`; `RSI_PI_MODEL`/`RSI_PI_PROVIDER`; needs `node_modules/@earendil-works/chord` (+ siblings) and `libatomic`. |

## One Configuration Model Across All Five Harnesses

Per-harness environment variable names are no longer parsed independently by each engine: they are declared directly on the engine classes (`driver_settings` / `driver_defaults` / `driver_required`; see `src/multivac_rsi/runner/cli_glue.py`) and resolved through the shared `driver_setting()` helper. Consequently:

* **The driver selected in the run config takes precedence over the process environment** across every variable alias—a stray `RSI_<ENGINE>_MODEL` baked into a worker image cannot override the model chosen for the current run. Within the same source tier, a harness-specific variable takes precedence over shared `OPENAI_*` variables.
* **When a run forgets to select a model, all five harnesses emit the exact same diagnostic pattern**:
  `codex has no gateway model: set RSI_CODEX_MODEL or OPENAI_MODEL, or select one in the run config's agent driver`. Previously, OpenCode and Pi each emitted their own phrasing, Codex wrote a profile missing a `model` line, and DSH silently fell back to its SDK default model.
* This requirement applies **only when an endpoint is configured**. Without an endpoint there is no gateway to target, so Codex using its native login or DSH using its built-in DeepSeek adapter remains a valid configuration.
* Rendered provider config files (Codex's `config.toml`, OpenCode's `opencode.json`, Pi's `models.json`) are likewise declarative—specifying file paths, keys, and which driver setting populates each field; see `src/multivac_rsi/runner/provider_config.py`. The file formats themselves are dictated by each CLI and cannot be changed.
* **Credentials are always written by environment variable reference, never by literal value**—Codex writes `env_key = "OPENAI_API_KEY"`, OpenCode writes `{env:OPENAI_API_KEY}`, and Pi writes `$OPENAI_API_KEY`. Because worker workspaces and artifacts are collected after execution, any literal API key written to disk would be harvested along with them.
* DSH's provider defaults to empty (allowing the SDK to pick its built-in DeepSeek adapter), whereas Pi's provider defaults to `openai` and the remaining three default to `newapi`—a distinction now visible directly in the declarative table rather than buried in procedural code.

## DSH env

| Var | Role |
|-----|------|
| `DSH_MODEL` | model id (e.g. `gemini-3.8-flash`) |
| `DSH_PROVIDER` | default `deepseek-official`; **never** `openai` |
| `DSH_BASE_URL` / `DEEPSEEK_BASE_URL` / `OPENAI_BASE_URL` | gateway `/v1` |
| `DSH_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | bearer |
| `RSI_MAX_TOKENS` / `DSH_MAX_TOKENS` | reply budget; default **65536** (64k); Gemini clamped to 65536 |
| `RSI_AGENT_TIMEOUT_S` | default SDK route: RPC response deadline and provider stream idle deadline; 7200 seconds maps to `streamIdleTimeoutMs=7200000` through the SDK loader overlay; does not cap the whole Agent turn |

## Pi vendor checklist

Under `docker/agent-runner/vendor/` (**gitignored** — sync, do not force-add):

| Path | Purpose |
|------|---------|
| `lib/libatomic.so.1*` | Node/Pi on slim; image sets `LD_LIBRARY_PATH=/opt/harness/lib` |
| `pi/node_modules/@earendil-works/{chord,pi-agent-core,pi-ai,pi-tui}` | Pi runtime deps (e.g. `0.85.1`) |
| `pi/` coding-agent tree + `bin/pi` | CLI entry (separate from the four modules) |

Sync steps:

1. Copy `libatomic.so.1*` into `vendor/lib/`.
2. Unpack `pi-earendil-modules.tgz` into `vendor/pi/node_modules/@earendil-works/`.
3. Confirm Dockerfile `COPY vendor/pi/` lands modules at `/opt/harness/pi/node_modules/...`.
4. Ship via `rsi-full-vendor-sync.tgz` + `scripts/hdev-rebuild-full.sh` on control-host (see [AGENT_RUNNER_IMAGE.md](AGENT_RUNNER_IMAGE.md)).

Pi model/API env: `OPENAI_API_KEY` / `RSI_PI_*` (below). After vendor is complete, smoke with `RSI_HARNESS=pi` and `RSI_DISABLE_PROXY=1`.


## Pi env

| Var | Role |
|-----|------|
| `RSI_PI_BASE_URL` / `OPENAI_BASE_URL` | writes `~/.pi/agent/models.json` `baseUrl` |
| `RSI_PI_MODEL` / `OPENAI_MODEL` | `--model` |
| `RSI_PI_PROVIDER` | `--provider` (default `openai`) |
| `OPENAI_API_KEY` | referenced as `$OPENAI_API_KEY` in models.json |

Vendor: mount or bake `node_modules/@earendil-works/{chord,pi-agent-core,pi-ai,pi-tui}` and `libatomic` (`LD_LIBRARY_PATH`).

## Codex turn-end residual

See [CODEX_TURN_END.md](CODEX_TURN_END.md): disable `remote_compaction_v2` for NewAPI/Gemini; honest degrade only when DONE+release evidenced.
