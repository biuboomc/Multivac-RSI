# Monitor Real-Time Console

The current scope of this component is Monitor; refactoring the SCP-Lab compute protocol is owned by another developer. The console does not depend on any concrete `ComputeBackend` and does not invoke `rjob`, training, or evaluation interfaces.

## Launch

Install Multivac-RSI on a machine with access to the run directories, then run:

```bash
multivac-rsi-monitor --config examples/monitor_config.json --port 8766
# Or point directly at one or more parent directories containing run directories
python -m multivac_rsi.monitoring.server --runs-root /path/to/runs --port 8766
```

The server binds exclusively to `127.0.0.1`. For remote access, forward the port over an SSH tunnel:

```bash
ssh -N -L 8766:127.0.0.1:8766 control-host
```

Open `http://127.0.0.1:8766` in a browser. There are no third-party frontend or CDN dependencies. Endpoints that expose full records are intended for human operators; never expose them directly to research Agents or to the public internet.

## Implemented capabilities

- Aggregates runs across the specified root directories, supports search by task or run name, and filters for live runs or runs needing attention; refreshes every 3 seconds, where pausing affects only screen updates.
- Displays a recent action stream and per-run summaries, linking attempts, roles, leases, and source event file locations.
- Renders external evaluation curves and individual receipt details grouped by evaluator fingerprint, split, phase, and metric. Zero scores are preserved; missing scores are never fabricated; skipped rounds are not connected by lines; and points missing protocol or split metadata are plotted strictly as isolated markers. Metric units and optimization direction are selectable via configuration.
- Renders an improvement step chart: when a run is selected, plots "current best score vs. cumulative full-stack tokens at submission time" across the entire layer stack containing that run (for a single-layer run, the run itself). Each point that sets a new best score is annotated with the first sentence of the `rationale` written by the Agent at evaluation submission; non-improving candidates are plotted as `x`; submitted candidates still awaiting a score are plotted as hollow circles (with failed evaluations colored distinctly); and upper-layer activation decisions (submitted modification vs. inspected without change) are plotted by layer along the bottom, with full text and `changed_surface` available on hover or in the table below. The data shares the same implementation as `scripts/attempt_curves.py` (`multivac_rsi.monitoring.curves`): scores come from evaluations of the lowest-layer run, token counts come from amounts settled at submission time across every `ledger.jsonl` in the stack, and upper-layer decisions come from each layer's `control/layer/activations.jsonl`. Optimization direction prefers configured `metrics.<id>.direction`, falling back to the direction declared in `run_intent.evaluation` in the run's task spec; if neither is present, only raw score points are plotted without a step line. Annotations make no LLM calls.
- Paginates platform events or native session archives using raw event fields, verifying digests on archive members. Historical sanitized archives are explicitly labeled and cannot be reconstructed into lossless originals.
- Newly configured runs automatically write control-process heartbeats, cached resource state, and overall workflow outcomes. An Agent session ending does not mean final evaluation has finished. An expired heartbeat is reported as unknown rather than inferred to mean the process has stopped.
- The resources view displays cached lease states and requested resource shapes, reporting unmeasured GPU utilization and VRAM as unknown. It performs no extra GPU probes, API calls, or scheduler operations.
- Both the overview and individual run rows show settled tokens, pending reservation upper bounds, and cumulative settled GPU-hours; expanding "Process & Resources" reveals budgets, requests with uncertain outcomes, queue/provisioning durations, requested GPU/CPU/memory, and per-lease breakdowns. Requested specifications come from heartbeats or ledger-anchored, digest-verified operation compute receipts and do not represent actual scheduler allocations.
- Native trace retention adds `agent.evidence.trace_content`, defaulting to `original`, with `sanitized` as an explicit opt-in. Original mode preserves the raw recorded bytes of the native session without overwriting them with summaries. Because an Agent's own tools can inspect its scoped driver credentials, those credentials appear in raw traces if the session prints environment variables; whenever known injected credentials are detected, every occurrence is replaced with `[REDACTED]` and the replacement count (`redacted_credentials`) is recorded in each file entry, the manifest, and the retention receipt—never silently rewritten. If byte-exact replacement is impossible, retention is still refused. Recovery checkpoints independently retain their existing verification rules.

## Data sources and limitations

`monitor_trajectory.jsonl` and `gate_audit.jsonl` provide live control actions during a run, while detailed native traces come from `session_evidence.tar.gz` archived at session teardown. Continuous in-flight streaming of full native messages is not implemented in this raw Monitor view, so this UI cannot display unarchived native messages before teardown. `layout.native` can be configured to read existing live JSONL sources, and new sources can be integrated via standalone observation adapters without altering the Agent loop.

Older runs lack the newer control-process heartbeats and overall workflow outcomes, so their liveness defaults to unknown; an Agent session-end record is never treated as proof that all resources have stopped. Historical official results and development scores retain their respective protocol identities and are not forcibly compared across runs.

File layout paths for `events/broker/receipts/archives/native/reports/compute_requests` can be overridden via the `layout` configuration, provided every path remains inside the run directory. By default, Monitor reads only declared file categories, does not follow absolute paths recorded inside receipts, and offers no arbitrary file download; symlinks and out-of-bounds paths are rejected.

Usage metrics come from `ledger.jsonl` at the run root, reusing Budget's integrity verification and request-state rules via in-memory replay only; nested child-Host ledgers sharing a budget are not double-counted. Receipts sharing a `charge_id` or `lease_id` are deduplicated, and conflicting or corrupted entries report unknown. Reservations are computed from the latest state of each request, with `uncertain` requests retaining their upper bound rather than counting as actual usage; separate input/output/reasoning breakdowns and monetary costs are not extrapolated when reliable records are absent. Runs with no cumulative token cap are distinguished from runs missing configuration. Settled tokens are aggregated by the purpose recorded on each request into `tokens_by_purpose` (`agent`, `harness_evaluation`, etc., with unrecorded purposes bucketed under `unattributed`); requests where the client disconnected mid-stream and settled against in-stream reported counts or the reservation upper bound are counted under `partial_settlements`. GPU-hours equal settled GPU count multiplied by held duration, separating actual hold time lost to infrastructure failures from GPU-hours charged against the task budget; unfinished leases are not yet posted to the ledger and cannot be used to estimate real-time GPU utilization.

Ledger reads parse all complete records and cache by file identity, size, and modification time rather than tail-slicing cumulative totals. Incomplete trailing records are held back from totals with a notice; ledgers exceeding `max_file_bytes` (default 8 MiB) report unknown, and this limit can be raised per deployment. This interface observes currently existing files and makes no claim to recover deleted history after log rotation. Overview totals aggregate across all discovered runs with valid ledgers (including historical runs) and display the count of covered runs; missing runs are not treated as zero.

For evaluators that publish only scalar `baseline` / `selected` summaries, `score_views` can be configured to declare the summary path, metric, split, phase, and the canonical evaluation receipt location for the same candidate; a point is added to charts only when both candidate identity and score match the receipt. The example configuration includes such a declaration for Formal413, and the parser never branches on task names. A metric's `range` bounds the nominal display axis, `direction` defines whether higher or lower is better, and `unit` selects raw score versus percentage display; actual scores falling outside the declared `range` are still preserved without clipping data.

Large numbers of runs are indexed progressively in the background and paginated at 8 runs per page. Runs without a heartbeat that exhibit recent activity are labeled "recent activity / process unconfirmed" rather than reporting the control process as online. Observation timestamps for new-run heartbeats and pre-existing activity are tracked separately.

When data is missing on the read side, Monitor returns missing/unknown: it never repairs ledgers, restarts runs, refreshes the Broker to trigger scoring, or turns UI rendering into new Agent decisions. Summaries are currently structured projections of recorded events and invoke no extra LLM. True N-layer RSI, live GPU telemetry collection, and statistical significance inference are outside the scope of this implementation.

## Raw commands and redaction: screen output is not cleared for external sharing

The runs console (`python3 -m multivac_rsi.runs` and its web counterpart) displays raw commands executed by the platform inside lease sessions, and the `multivac_rsi.activity` timeline additionally displays raw arguments passed by the Agent when invoking tools.
Both surfaces pass text through `multivac_rsi.redaction` before rendering, but **this redaction layer is partial**: it catches common patterns, not every possible spelling.
**The raw-records view of Monitor documented on this page does not pass through `multivac_rsi.redaction`**: paginated platform events and native session archives are displayed as stored. How native archives are processed at retention time depends on the run configuration `agent.evidence.trace_content` (recorded in the archive manifest's `sanitized` field): the default `original` preserves the raw bytes of the session trace, replacing only known credentials injected into the run by value (with replacement counts recorded in `redacted_credentials`); when `sanitized` is explicitly selected (`multivac_rsi.runner.trace_evidence`), strings matching `sk-…` and `Bearer …` are additionally scrubbed, and JSON fields whose key contains `api_key`, `authorization`, `password`, or `secret`, or ends with a standalone `token` segment, have their entire value replaced—a name-based rule that inspects only JSON object keys rather than CLI assignments, flags, or HTTP headers, making it narrower than the redaction layer described below.
Consequently, commands, arguments, timelines, and raw records shown on these screens **must never be treated as safe to screenshot or copy-paste externally**; inspect everything manually before sharing outside your environment.

Redaction applies two rules for credentials plus a separate rule for network addresses (see "Addresses" below).

**By value.** Strips every secret value held by **the rendering process itself** (`multivac_rsi.failure_text.secret_values()`, reading the console process's own environment), wherever it appears.
Because the console is not the run controller and ordinarily does not hold a run's own secrets, this rule usually has no effect on run-scoped credentials.

**By name.** Whenever a syntactic slot's name indicates that it carries a credential or network proxy, the value in that slot is replaced with `[REDACTED]`.
Covered positions include: assignments (`NAME=value`, `name = "value"`), long flags (`--name value`, `--name=value`), quoted fields (`"name": "value"`),
HTTP headers (`Authorization`, `Proxy-Authorization`, `Cookie`, `Set-Cookie`, plus hyphenated header names matching credential rules such as `X-Api-Key`; the entire header value is masked regardless of any leading auth-scheme word),
the password portion of `curl -u` / `curl --user`, and the password portion of URL userinfo (`user:password@`). Nested positions inside a value (`RUN="API_KEY=..."`, `--build-arg HF_TOKEN=...`) are scanned as well.
How names are classified: after splitting on `_`, `-`, `.`, and camelCase boundaries:
- If the final segment is `key`, `token`, `secret`, `password`, `passwd`, `credential(s)`, `auth`, `authorization`, `bearer`, or `apikey`, or ends with `password`, `passwd`, `token`, `secret`, `apikey`, or `credential` (e.g., `PGPASSWORD`), it is treated as a credential;
  however, if the segment immediately preceding `key` or `token` belongs to the **known-benign allowlist** (`cache_key`, `primary_key`, `eos_token`, etc.; the full list and per-entry rationale live in `multivac_rsi.redaction.BENIGN_BEFORE`), it is exempted—as is a bare lowercase `key`.
  If any other segment in the name signals a secret (`secret`, `private`, `password`, `api`, `access`, etc., such as `secret_cache_key`), the benign allowlist does not exempt it.
  Any name ending in `key` or `token` whose preceding segment is not on the benign allowlist is masked unconditionally: `RSI_DRIVER_KEY`, `RSI_BRAINBOX_KEY`, and an unseen `FOO_KEY` are all masked (plural `keys` / `tokens` are excluded; see below);
- If the final segment ends with `pwd` and is preceded by another segment (`MYSQL_PWD`, `DB_PWD`, `DB_OLD_PWD`), it is treated as a password; only when the entire name is `<directory-word>_pwd` (`OLD_PWD`, `PREV_PWD`, across the 12 directory words in `PWD_PLACES`) or bare `PWD` / `OLDPWD` is it treated as a working directory and left unmasked;
- If any segment is `cookie`, it is treated as a session credential;
- If one segment is `proxy` and another segment is a network term (`http`, `https`, `no`, `all`, `url`, `host`, `driver`, `scope`, etc.), it is treated as a proxy setting; a bare `proxy` counts only when its value looks like an address.

Values shorter than 6 characters or consisting solely of a variable reference (`$DRIVER_KEY`) are not masked. Where a display surface truncates to a prefix, a masked value is replaced starting from its opening position regardless of whether its closing quote or `@` falls before or after the cut point.
Every redaction is tallied by `(category, name, count)` (`masked` in the timeline summary), never recording the secret value itself. If a benign parameter name starts blanking out large swaths of a timeline, it surfaces here as an unusually high count.
**These counts can detect over-redaction, never under-redaction**: an unmasked secret never registers in any counter. The risk of the benign allowlist lies squarely in that blind spot—if an allowlisted name actually carries a live secret, neither the screen nor the counters will warn you.

**What name-based redaction cannot guarantee**: any secret whose slot name does not look like a credential—and whose value the console process does not hold—**is displayed verbatim**. Known unmasked patterns (all pinned in `NOT_BY_NAME` in `tests/test_redaction.py`) include:
- Names that do not identify themselves as credentials: `export X=<secret>`, or plural `API_KEYS=<secret>` (plurals are intentionally excluded because `sort_keys` and `max_tokens` are ordinary code identifiers);
- Values with no name at all: positional arguments (`tool <secret>`, `echo <secret>`), short single-dash flags (`mysql -p<secret>`, `sshpass -p <secret>`), and bare secrets pasted mid-text;
- Header names that are neither one of the four fixed header names above nor hyphenated: `curl -H 'apikey: <secret>'` (whereas `apikey: <secret>` on its own line is masked under the YAML rule);
- Names on the benign allowlist with no secret-signaling segment elsewhere in the name, regardless of what they actually hold: `cache_key=<secret>`;
- Names whose entire structure is `<directory-word> + pwd`: `OLD_PWD=<secret>`;
- Flags starting with `--no-`, which are always parsed as boolean switches so the following token is not treated as their argument: `--no-verify-token <secret>`.

**Tool outputs and Agent text.** The activity timeline also sends full tool output text, Agent messages, and plaintext thinking (`output`) to the screen through the exact same rules,
plus two additional rules: PEM private-key blocks are masked in full from the `BEGIN` line through the matching `END` line (or to the end of the text if truncated before `END`; conversely, an orphan `END` line with no `BEGIN` masks from the start of the text—or the preceding `END` line—up to that `END` line, while certificates and public keys are left unmasked; counted in `masked.key_blocks`); and credentials matching vendor-published token shapes (GitHub, AWS access key IDs, `sk-` keys, Hugging Face, Slack, Google API keys, GitLab, JWT) are masked in full—including their prefix—whether or not a name appears nearby (counted by kind in `masked.token_shapes`). Commands and arguments also pass through token-shape redaction.
Five common families of output patterns remain visible verbatim on screen (with the fifth exposing only its trailing half): values with no adjacent name (including an Agent repeating a secret it read), space-separated `name value` pairs outside netrc syntax, unquoted `name: value` pairs that are not single-line credential-named YAML entries (bare `key:` and `tls.key:` remain unmasked even on their own line), dotted names whose final segment is not an exact credential word, and the substring after `, ` when a dotted credential name's unquoted value itself contains a comma followed by whitespace.
Concrete examples for each family and what timeline UIs fold by default are documented in [Activity Timeline · What remains visible in screen output and text](ACTIVITY.md#what-remains-visible-in-screen-output-and-text).

**Addresses.** Handled and counted as a category separate from credentials (`masked.addresses` in the timeline summary, tallied by replacement placeholder). Commands, arguments, and error text all pass through address masking:
- **Site-owned addresses are replaced by value with their placeholder names.** The console loads the local machine's site profile (`multivac_rsi.site_profile.find_profiles`, git-ignored), and every address-valued entry—URLs, `[user@]host[:port]`, individual items in comma-separated lists, and registry hosts in container image references—is rendered using the repository placeholder syntax: `{site:NAME}` for a full-value match and `{site:NAME:host}` for the host portion inside a larger value. File paths and filenames are not treated as addresses. Replacements match whole tokens only (`ctl.example.test.other` is untouched). A proxy slot whose value has already been reduced solely to `{site:…}` is not re-masked as `[REDACTED]`, letting operators see which site profile entry is in use.
- **Private, shared (CGNAT), and link-local IPv4 addresses are always masked.** Addresses in `10/8`, `172.16/12`, `192.168/16`, `100.64/10`, and `169.254/16` are rendered as `[ADDRESS]` **with the port preserved** (so `[ADDRESS]:22` is still recognizable as SSH). Loopback addresses and `0.0.0.0` are not masked; substrings immediately flanked by digits or dots are not treated as IPv4 addresses (version strings like `1.10.0.0.1` remain completely untouched).
- **Public IPv4 addresses not declared in the site profile are displayed verbatim.** The platform cannot distinguish your site's own public IPs from arbitrary public addresses, and masking all IPv4 literals would corrupt version numbers and test fixtures; add any sensitive public IP to the site profile to mask it.
- **IPv6 addresses and internal hostnames are not masked by shape.** Shape-based address masking recognizes IPv4 only; `*.svc`, `*.cluster.local`, and site-specific internal domains lack a collision-free shape, so shape-masking them would clobber ordinary dotted identifiers in code. They are masked by value only when listed in the site profile.
- **Site profile key names appear on screen** (the `NAME` in `{site:NAME}`). Standard keys committed in repository templates (`examples/sites/example.json`) are already public, but `values` permits arbitrary custom keys: never embed hostnames, personal names, or sensitive deployment metadata inside a site-profile key name.
- When no site profile can be loaded, only shape-based IPv4 masking runs, and the timeline summary explicitly records why (`masked.site_addresses`: `loaded`, `none on this machine`, `profile missing`, or `unreadable (…)`), never degrading silently.
- The raw-records view of Monitor on this page does not apply address masking either (as noted above, Monitor does not run `multivac_rsi.redaction`).

## API

- `GET /api/runs`: Run overview, latest event, resource observations, and score groups.
- `GET /api/runs/{id}`: Single-run observation projection.
- `GET /api/runs/{id}/steps`: Improvement step chart for the layer stack containing the run (`points` carrying `best` / `improved` / `label` / `rationale`, alongside `pending`, `layers`, and `total_tokens`); cached for 20 seconds per stack. Returns `status: "no_scores"` when no evaluation scores exist, or `status: "ambiguous"` when multiple runs in the stack maintain independent evaluations.
- `GET /api/runs/{id}/sources`: Allowed log/trace sources available for reading.
- `GET /api/runs/{id}/sources/{source}?after=0&limit=100`: Incremental JSONL read; returns `generation` and the next byte cursor so subsequent requests can pass `generation` to detect file rotation.
- Calling the same source endpoint on a native archive without `member` returns the archive member list; passing `member=...&after=0` paginates the native JSONL member where `after` is a line number.

All API endpoints are strictly read-only, and error responses never return raw exception tracebacks. Any external UI can consume this same API.
