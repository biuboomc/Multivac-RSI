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

## 一套配置概括五个 harness

下面每个 harness 的变量名都不是各自读各自的了：它们声明在引擎类上
（`driver_settings` / `driver_defaults` / `driver_required`，见
`src/multivac_rsi/runner/cli_glue.py`），由共用的 `driver_setting()` 解析。所以

* **run config 里选的驱动优先于进程环境**，而且是跨所有名字的优先——worker 镜像里
  残留的 `RSI_<ENGINE>_MODEL` 不会盖掉这次 run 选的模型。同一来源内部，harness 自己的
  名字优先于共享的 `OPENAI_*`。
* **一个 run 忘了选模型，五个 harness 给同一句话**：
  `codex has no gateway model: set RSI_CODEX_MODEL or OPENAI_MODEL, or select one in the
  run config's agent driver`。以前是 OpenCode 和 Pi 各自一句、Codex 写出一份没有 model
  行的 profile、DSH 直接用 SDK 默认模型。
* 这个要求只在**配置了 endpoint**之后成立。没有 endpoint 就没有网关可谈，Codex 用自己的
  登录、DSH 用内置 deepseek 适配器，都是正当配置。
* 写进文件的那一份（Codex 的 `config.toml`、OpenCode 的 `opencode.json`、Pi 的
  `models.json`）也是声明的：路径、键、每个值取自哪个设置，见
  `src/multivac_rsi/runner/provider_config.py`。文件格式本身由各 CLI 规定，改不了。
* **凭据永远只写变量名**，不写值——Codex `env_key = "OPENAI_API_KEY"`、OpenCode
  `{env:OPENAI_API_KEY}`、Pi `$OPENAI_API_KEY`。worker 的 workspace 和产物是要收走的，
  写进去的 key 会跟着一起被收走。
* DSH 的 provider 默认留空（SDK 自己选内置 deepseek 适配器），Pi 的 provider 默认是
  `openai` 而其余三个是 `newapi`——这个差别现在写在声明里看得见，不再埋在代码里。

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

See [CODEX_TURN_END.md](../CODEX_TURN_END.md): disable `remote_compaction_v2` for NewAPI/Gemini; honest degrade only when DONE+release evidenced.
