# Agent Drivers and Target Model Separation

`Multivac-RSI` separates every RSI run into two distinct model chains. The **Agent driver** generates the next action of the primary research Agent; the **target model** is the model trained, deployed, and evaluated by the task package. `GenerationRegistry.serve_url` belongs exclusively to the target model and never automatically becomes the Agent driver.

## Modules

| Module | Responsibility | Visible to Agent? |
| --- | --- | --- |
| `AgentContext` / `AgentGate` (`Unified Gate`) | Exposes task projections, compute leases, training, inference, internal checks, and ACL-filtered feedback to the Agent | Yes (projected interface only) |
| `ThreeBlockKernel` / `InnerLoop` | Structural skeleton of the `Execute -> Test/Observe -> Reflect/Improve` loop (`Unified Loop`) | Agent determines the content |
| `AgentHarness` / `HarnessExecutor` | Persistent sessions, workspace management, tool execution, and multi-turn state; currently ships five adapters: `claude-code`, `codex`, `dsh`, `opencode`, and `pi` (the harness ID must be specified explicitly; `harness_engine.BUILTIN_ENGINES` is the single source of truth, printed by `python -m multivac_rsi.harness_engine`) | Agent runtime |
| `AgentDriver` | Model inference interface powering the primary Agent, metering token usage, health status, and model fingerprints | Via completion results only |
| `Host` / `PolicyGateway` | Budgets, leases, secrets, auditing, recovery, and information boundaries | No |
| `Monitor` / `TrajectoryJournal` | Method admission, anti-cheating checks, evidence integrity, trajectory auditing, and gate/cycle state monitoring | No |
| Task package / `EvalBroker` | Task datasets, training commands, baseline solvers, splits, raw evaluators, and hidden evaluations | Hidden splits and raw evaluators are invisible |
| `GenerationRegistry` / `serve.py` | Target weight copying, model deployment, health checks, and generational handover | Exposes permitted endpoint metadata only |

The stable contract of `AgentDriver` consists of `complete`, `health`, usage snapshots, and `fingerprint()`. A fingerprint identifies only the controller model identity; endpoint URLs, API keys, and provider-specific secrets never enter the Agent projection.

## Driver configuration and transport

`src/multivac_rsi/agent_driver.py` provides a unified `OpenAICompatibleDriver`. Any serving backend or gateway exposing `/v1/chat/completions` and `/v1/models` — including vLLM, SGLang, LiteLLM, and NewAPI — integrates through the same client:

```python
from multivac_rsi import OpenAICompatibleDriver, Host

driver = OpenAICompatibleDriver.local_serve(
    "http://127.0.0.1:8000/v1", model="my-agent-model"
)
host = Host.create(task, backend, run_dir, agent_driver=driver)
```

When using `HarnessExecutor`, passing the same `AgentDriverSpec` (or setting `RSI_AGENT_BASE_URL` and `RSI_AGENT_MODEL`) maps the endpoint and model uniformly across Codex, DSH, OpenCode, and Pi in a single step. That mapping exists solely inside the harness process environment; API keys remain governed by the Host/process secret boundary and are never written to configuration files, budget ledgers, or trajectory logs.

Commercial or hosted API gateways are simply another `kind` (`openai_compatible`) on `OpenAICompatibleDriver`, sharing the exact same interface as `local_serve` rather than baking NewAPI-specific environment variable conventions into platform core. `health()` performs a readiness check only, and `describe()` returns the endpoint, model fingerprint, and usage counters while omitting credentials.

`AgentDriverSpec.api_protocol` accepts either `chat_completions` or `responses`, paired with `output_limit_parameter` to name the corresponding output-token limit field; this specification must propagate intact to both the worker and the Harness. A frozen runtime driver specification takes precedence over compatibility environment variables, falling back to `from_env` only when no runtime driver spec is supplied. DSH's `responses` path configures its installed `llm-pi-ai` layer via a configuration overlay, and parameter wire format is never guessed from model names. For current token allowances, live SDK verification, and provider channel caveats, see [Generation Allowance and Protocols](AGENT_GENERATION_ALLOWANCE.md).

Configured launches convert the persistent budget's start timestamp into an absolute wall-clock deadline passed down to the Agent Runtime. Restarting a worker never grants a fresh full duration, nor can edits to the workspace inventory extend the deadline. The loop checks the deadline before starting each model turn and immediately upon turn return; it does not yet abort an in-flight HTTP model request mid-turn, nor does deadline propagation imply live reconnection to a prior worker or session. Research stop rules and the driver's 7200-second per-request timeout operate independently; see [Deadline Authority Evidence](progress/2026-10-10-agent-deadline-authority.md).

The DSH SDK's default `deepseek-official` provider route works against OpenAI-compatible gateways and local model servers alike. The driver's `timeout_s` (mapped into the process environment as `RSI_AGENT_TIMEOUT_S`) binds both the SDK's RPC response deadline and the provider's `streamIdleTimeoutMs` (where 7200 seconds maps to a 7,200,000 ms stream-idle timeout). The latter is injected via the SDK's official loader overlay file containing timeout values only — never endpoints or API keys. Note that the SDK's RPC deadline does not cap the total wall-clock duration of `run()` while actively receiving session notifications across a turn, nor can client settings override an upstream model provider's server-side stream timeout. Other registered DSH providers must enforce timeout semantics in their respective adapters; diagnostics on the default route must not be extrapolated to claim every provider route is verified.

Configuration composition checks have been executed against a live installed DSH SDK, passing 42 checks each on Windows and Linux; see [Timeout Binding Evidence](evidence/2026-10-09-dsh-provider-timeout-binding.json). Those checks verify configuration binding rather than a two-hour live model request and cannot prevent an upstream gateway from closing idle connections early. Pre-existing AI4AI v7 snapshots were not hot-patched with this fix and retain their original SDK `TIMEOUT`/`TRANSPORT` events.

## Invocation sequence for a task run

Audit trajectories and resumable checkpoints for DSH sessions are configured independently: `agent.evidence.native_trace` retains redacted audit JSONL files, whereas `agent.evidence.native_checkpoint` (`disabled` by default, `optional`, or `required`) retains unredacted raw text-session files suitable for session restoration. Checkpoint export never mutates raw session bytes and refuses to save whenever leaked credentials, an unfinished turn, external attachment dependencies, or identity mismatches are detected; under `required`, a refusal fails the overall run report. Before releasing the compute lease, the Host validates and stores checkpoints under private `agent_process/native_checkpoint/` without projecting them to the Agent or outer layers via Monitor feedback.

Currently, native checkpoints support DSH text sessions only. Live SDK tests have verified exporting a checkpoint to an archive, installing it into a fresh profile, restoring conversation history, and continuing tool execution using a 0-GPU scripted driver; this does not by itself prove live AAR/AI4AI continuation, reattachment to a running worker, or full workspace recovery. See [Native Restoration Evidence](progress/2026-10-10-native-dsh-restoration.md) for details. Redacted audit trace archives must never be substituted for native checkpoints.

1. The Host loads the task package and instantiates the `AgentDriver`; the target model does not thereby become the controller.
2. The Harness launches inside the Agent workspace, reads the driver configuration, and maintains the multi-turn session.
3. The Agent observes permitted task context through `AgentContext` and requests `TRAIN`, `INFER`, or `DEPLOY` leases through `AgentGate` (`Unified Gate`).
4. The Host executes training, deployment, and hidden evaluation, returning feedback strictly at the granularity permitted by the task specification.
5. On the Host side, `Monitor` audits method declarations, candidate paths, anti-cheating rules, evidence chains, and trajectories; it may reject non-compliant submissions, never writes rationales on the Agent's behalf, and never leaks hidden scores into the Agent-visible trajectory.
6. The Agent refines training samples, solvers, or training configurations and repeats the inner loop while the outer loop enforces attempt limits, deadlines, and stop conditions defined by the task package.
7. Upon generational handover of the target model, the Host health-checks the new target serving endpoint before updating `GenerationRegistry`; this handover leaves the `AgentDriver` unchanged unless the task configuration explicitly requests a driver switch.
