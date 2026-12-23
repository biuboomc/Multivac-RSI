# Parity Across Both Consoles and the Command Line

The v0.2 requirement is that operators can perform everything available on the command line (inspecting, operating, launching, and cleaning up runs) from both the web console and the TUI.
This table is **measured directly against the source tree**: every cell resolves to its concrete call site in code. `tests/test_console_parity.py` runs the exact same check against the same manifest, keeping the table and codebase locked together so that adding a new CLI subcommand without wiring up the consoles fails the test suite immediately.

| Action | Command Line | Terminal Console | Web Console |
|---|---|---|---|
| list runs | `python -m multivac_rsi.runs` | **Yes** | **Yes** |
| storage status | `multivac_rsi.storage status` | **Yes** | **Yes** |
| release one run | `multivac_rsi.storage release` | **Yes** | **Yes** |
| release a group | `(no command line)` | **Yes** | **Yes** |
| reclaim a whole root | `multivac_rsi.storage reclaim` | **Yes** | **Yes** |
| collect the store | `multivac_rsi.storage gc` | **Yes** | **Yes** |
| restore from trash | `multivac_rsi.storage gc --restore` | **Yes** | **Yes** |
| pin / unpin a run | `multivac_rsi.storage pin / unpin` | **Yes** | **Yes** |
| start a run | `multivac-rsi-run CONFIG` | **Yes** | **Yes** |
| stop a run | `(signal the controller)` | **Yes** | **Yes** |
| repeat a run | `(re-run the config)` | **Yes** | **Yes** |
| read a run's journal | `(read the files)` | **Yes** | **Yes** |
| compare runs | `(read the files)` | **Yes** | **Yes** |
| list outside steps | `multivac_rsi.human_step list` | **Yes** | **Yes** |
| answer an outside step | `multivac_rsi.human_step report` | **Yes** | **Yes** |
| build framework images | `multivac-rsi-images prepare` | — | — |
| resolve a wheelhouse | `multivac-rsi-images resolve` | — | — |

The two `—` entries are deliberate: `multivac-rsi-images` builds and pushes container images, requiring Docker, registry credentials, and anywhere from several minutes to tens of minutes—making it a deployment operation rather than an interactive console action.

Both consoles render the same "storage status" panel using their own fast implementations: `storage_report()` on the web console and `Volume` on the terminal console. Both deliberately avoid `multivac_rsi.storage.status`, which attributes every byte back to individual runs by walking the entire runs root—a pass that takes minutes on production site volumes.

## Read and Write Are Distinct Permissions

On the web console, viewing an outside-step desk reads the run's own records and shares the same permission level as listing runs; **answering** a desk request alters what the run does next and therefore requires `--web-allow-desk`. Likewise, `--web-allow-release` gates storage reclamation (as well as pinning and unpinning), and `--web-allow-launch` gates starting and stopping runs. The terminal console runs directly on the host where the operator already holds a shell.

**Correction on 2026-11-21.** Pinning originally sat outside every permission flag: `/api/pin` was routed ahead of the permission check, so a web console that printed `"read-only"` at startup would still write pin markers into run directories on behalf of anyone clicking the button—and would equally unpin runs pinned by someone else, which is the exact step that allows subsequent storage reclamation to sweep those runs away. Pinning now shares the same permission boundary as reclamation: without `--web-allow-release`, the endpoint returns HTTP `403` and the page omits both buttons.

Two endpoints remain ahead of the write-permission gate, and **neither writes to the runs root**: `/api/compare` (read-only multi-run comparison) and `/api/sizes` (starting or stopping directory-size measurement). The latter is not purely disk-read-free: when a scan finishes, it caches results under the operator's own home cache directory (`~/.cache/multivac-rsi/sizes-<hash>.json`), and anyone with access to a read-only console can trigger a full traversal of the runs root. Because that imposes read I/O load rather than mutating any run, it is not gated behind a write flag; whether it should be rate-limited is tracked under the API and performance workstream.

## Before the Outside-Step Gap Was Closed

A loop declaring a stage not executed by the platform opens a request ticket under `loop/desk` inside the run directory and waits for a human response (at the path defined by `human_step.RUN_DESK`, a single constant shared across `loop_host` and both consoles). Prior to this fix, `python -m multivac_rsi.human_step report` was the only way to answer such a ticket, leaving console operators watching a paused run ask a question with no way to reply—the clearest gap in console-to-CLI parity.

**Correction on 2026-11-11.** The row above ("answer an outside step … **Yes** / **Yes**") was only **half true** on November 10: the terminal console had a keybinding and the web console exposed `POST /api/desk`, yet **nothing existed on the web page itself**—the identifier `desk` appeared in `runs_web.py` only in the server handler and nowhere inside the 57 KB client page script. An operator viewing the web page could see a run paused awaiting a reply yet had no UI to submit one. This was caught only upon actually fetching and inspecting the rendered page for the first time: throughout most of the platform's history, **nobody had ever opened that page**.

The page now renders a `"waiting on an answer"` banner above the run list aggregating unanswered requests across **every run on the machine** (an operator monitors the host as a whole rather than polling one run at a time, which is why `/api/desk` aggregates across runs). Each entry provides a value input, a note input, and `answer` and `decline` buttons; when the console runs without `--web-allow-desk`, the banner still appears but explicitly states that it is read-only and tells the operator how to submit an answer. Two lightweight regression tests now guard this class of defect: `tests/test_console_page_script.py` parses the entire inline page script with `node --check` and verifies that **every endpoint invoked by the client script corresponds to an actual route served by the HTTP handler**.

Live verification (2026-11-10, controller host): `execute_outside_step` opened a ticket on a real desk and blocked; a live `runs_web` server listening on a real port listed the ticket and wrote back the operator's answer; the blocked step received `Outcome.RETURNED value=182.5 reported_by='an operator at the page'`, and the desk cleared. Against the site's production runs root (176 runs), the same console served `GET /api/desk` in 2.9 seconds.

## Raw Trajectories: Layered Runs Do Their Work in Child Runs

v0.2 also requires presenting raw trajectories vividly. `/api/journal/<run>` already served raw lines as written, alongside event censuses and per-event filtering—but **only for the parent run**. Empirical inspection (2026-11-10, production site runs root) showed:

- Across 176 top-level runs there were **113 child runs**, nested up to 3 levels deep, totaling **47521 trajectory lines** that neither console could list
- In `ac001-val-ai4ai-double-20261109b`, the parent run contained 679 lines, of which **628 were `layer.await`**; the actual work lived in the child run's 256 lines—`lease.exec` (75), `layer.resume` (54), and `eval.attempt_status` (26)

As a result, the consoles showed the parent "waiting" while what the run was actually doing sat invisible in a subdirectory. Both consoles now navigate child runs directly:

| Console | How to Reach Child Runs |
|---|---|
| Web | `/api/run/<run>` enumerates child id, name, depth, and line count under `children`; `/api/journal/<run>?child=<id>` reads the child's trajectory; a row of switcher buttons above the trajectory view toggles between the parent and each child |
| Terminal | While viewing a run, press `c` to descend into a child run and `q` to pop back to its parent (backed by a descent stack so pressing `q` does not drop straight back to the top-level run list) |

Child run IDs are **never joined into filesystem paths directly**: each requested ID is matched strictly against the child runs discovered beneath that run directory, so traversal attempts like `children/../../etc/run` return HTTP `404`. Symlinked child directories are never followed—a run directory is site evidence, and a symlink pointing outside it is not part of the run. Nesting depth is bounded by `child_runs.MAX_CHILD_DEPTH`.

## The Three Score Columns: "Not Read Yet" Is Not "No Score Produced"

The `scored`, `best`, and `Δ` columns in the run list are not computed inline during listing: they come from `run_facts.AttemptSummaries`, an asynchronous background worker that walks every run's journal and ledger (taking roughly 45 s for the initial pass across 226 runs at this site). Consequently, the list endpoint **does not block** on that worker, serving whichever summaries have already landed on each refresh. By contrast, the single-run detail endpoint computes summaries synchronously: it already reads that run's score curve, so waiting for the background worker would read the same journal twice.

**Correction on 2026-11-17.** Before the background worker reached a run, `describe()` returned `best: null`, which the web page rendered as an **empty cell**—visually indistinguishable from a run that genuinely had no `best` score (for instance, when a task declares no optimization direction and therefore designates no single best attempt). A freshly started web console thus made an active site look as though nothing had ever produced a score: because the page auto-refreshes every 4 s, this state flashed by briefly on small installations, whereas on sites large enough to need the console most it persisted throughout the entire initial scan. Worse, only `scored` rendered `…` while pending; `best` and `Δ` stayed blank, so even the cue that scanning was still in progress appeared in only one of the three columns.

All three columns are now consistent: whenever `summarised` is `false`, all three render `…` (with hover text explaining that the run's score summary has not been read yet), reserving an empty cell strictly for "summary read, and no value applies here." `summarised` was already present on every row returned by `/api/runs`; the page script had simply ignored it. Both states are pinned deterministically in `tests/test_runs_web.py::test_a_listing_served_before_the_summary_lands_says_so`, which holds the background worker on a barrier before releasing it so the test verifies real behavior rather than racing the worker—unlike `test_the_listing_describes_a_run_the_way_the_terminal_console_does`, which previously raced the worker and failed roughly one quarter of standalone runs.

The terminal console still handles the pre-summary window differently and was left unchanged here: before the full summary lands, `score_text()` falls back to `facts.scores`, formatting count plus range (for example, `2 0.31…0.42`) to avoid implying an optimization direction. That is an equally honest representation, though the two consoles phrase that interim state differently.

## Ring, Conversation Stream, and Step Chart: Both Consoles Read the Same Functions

**Active runs.** Both the overview cards above the web run list (`GET /api/overview`) and the header lines above the terminal run list are produced by the same function, `runs_web.card()`: ring position (`runs_web.ring()`), latest activity step (`last()` from module `multivac_rsi.activity.feed`, drawn from pre-redacted lines), and token consumption alongside the declared ceiling (`budget.llm_tokens` in `task_spec.json`, omitting the denominator when undeclared). Both consoles therefore report the exact same stage position and status line.

**How position is known is stated explicitly everywhere.** For runs executing a configured `Unified Loop`, the stage position is recorded directly by the platform (`recorded`, rendered with a solid bar `│`); for runs without one (Agent-driven runs and outer layers above them), the position is rule-inferred from the category of the most recent tool call (`inferred`, rendered with a dashed bar `┆` and labeled `"inferred"`). When neither source yields a stage, the UI prints `"no place"` rather than guessing.

**Components consume pure JSON.** The ring, conversation stream, step chart, sparklines, and badges live together in a single file, `src/multivac_rsi/monitoring/static/ring_components.js`, mounted on `window.MultivacRsiUI`, issuing zero network requests and embedding zero URLs; the web console inlines this script verbatim into the HTML page (whose Content Security Policy permits inline scripts only). External pages—such as a project homepage or an archived replay—can load the exact same file and feed it the same JSON payloads: the full response from `/api/activity/<run>?since=0` can be saved as a static file, and `Conversation.apply()` replays incremental slices following the contract of module `multivac_rsi.activity.feed`. Every line of text is inserted as plain text nodes without ever passing through HTML parsing.

**Chart text is redacted server-side.** The `chart` payload in `/api/run/<name>` carries Agent-authored strings (per-attempt labels, rationales, change summaries, and outer-layer decision notes); every string now passes through `redaction.shown()` before leaving the server, matching the read-time redaction path applied to activity lines.

**Color palette restricted strictly to the eight README colors.** The web console, Monitor's `app.css`, and the terminal color table all share the exact same eight-color palette; neither red nor green is used, and error states are highlighted in bold beige alongside explicit text labels. `tests/test_runs_web_ring.py` extracts and checks **every** color literal appearing across the HTML page, JS components, and Monitor static assets (hex literals, functional forms such as `rgb()`, and named CSS colors) rather than checking only a CSS variable map; `tests/test_runs_terminal.py` pins the terminal palette to those same eight colors.

**Terminal graceful degradation.**
- **Terminal width:** At `≥120` columns, each active run occupies a single row; at `80–119` columns, active runs wrap to two rows and the table drops the `task` and `started` columns; at `<80` columns, only run name, status, and `best` remain, while active runs collapse into a single summary count line.
- **No-color (`NO_COLOR`, `TERM=dumb`, colorless terminals) and 8-color terminals:** No color pairs are allocated, relying solely on bold and dim attributes. Under `NO_COLOR`, `start_color()` + `use_default_colors()` are still invoked (without defining color pairs), because leaving curses uninitialized forces pair 0 to white-on-black and emits `ESC[37m`/`ESC[40m` on every line; `tests/test_ui_second_batch.py` pins this behavior by reading raw PTY bytes directly (bypassing `tmux`, which redraws attributes). Terminals supporting palette redefinition with `≥16` colors define the eight palette colors directly (placed at color indices `≥16` whenever slots exist so the user's base 16 theme colors remain untouched), while fixed 256-color terminals map to the nearest xterm color indices.
- **Non-UTF-8 terminals:** The entire screen falls back cleanly to ASCII: `│`→`|`, `┆`→`:`, progress bars use ` .:-=+*#`, and the ring renders as `( )` followed by the stage name.
- **Y-axis tick precision:** The two vertical-axis tick labels start at 4 significant digits and increment precision one digit at a time until the two formatted labels differ (up to 10 digits); if both underlying values are genuinely equal, only a single label is printed.
- **Single-run detail screen:** The ring position (`"where"` row) sits full-width inside the run header block. At `≥100` columns, the body splits into left and right halves separated by a two-column gutter so text from the left never bleeds into the right: the left half shows the step chart, candidate submissions, and layer activations, while the right half shows `"what it did"` (up to 16 entries). Below whichever half is taller, the ledger (`"recent"`) spans the full terminal width so commands are never needlessly clipped. A single LLM invocation writes three ledger rows sharing one `request_id` (`llm_request` reserved, `llm_request` dispatched, and `llm` settled); `run_facts.fold_requests` folds them in `"recent"` into a single line—`"llm call · duration · tokens"`, or `"llm call in progress"` while unsettled—summing token counts across all three rows without losing a single token.
- **Line overflow:** Any line exceeding the screen width (or column width in split view) draws `…` (`~` in ASCII) in its final cell uniformly inside `put`; callers no longer pre-slice strings themselves, avoiding pre-sliced strings that fill the exact width and masquerade as complete untruncated lines.
- **Currently active runs:** The time window extends through the present moment, labeled `(now)` and `so far`, with `so far` likewise shown in the `h` column of the web run table (`run_facts.window`)—because the last journal entry reflects only the last completed event, and a run quiet for thirty minutes is still running. Whenever a compute lease is still waiting on cluster allocation (latest entry in `compute_device.jsonl` has an empty, `pending`, or `starting` state and has not been released), the terminal status line, web run panel, and overview card all display `"waiting for compute: lease starting for 25m"` (`run_facts.placement`); scheduler queue messages are not persisted to disk, so only elapsed wait duration is reported.
- **Step chart:** A reference evaluation is treated strictly as a baseline rather than a plotted attempt point and never enters `best`. When only a reference score exists, the terminal header prints `best —` and the chart body prints a single line, `"reference 0 at … · no scored attempt yet"`; the web console likewise prints that single sentence without plotting a curve. When all plotted points share the exact same x coordinate, the x-axis prints a single tick label. In split-column mode, panel titles truncate cleanly to their column width (`…`) instead of colliding mid-line with right-aligned annotations. At `<100` columns, panels stack vertically in order: step chart, submissions, layer activations, `"what it did"` (up to 8 entries), and ledger.
