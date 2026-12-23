# Rename Migration Guide: `rsiplat` -> Python package `multivac_rsi` / `multivac-rsi`

The product is named **Multivac-RSI**. Starting after AC002, the Python package was renamed from `rsiplat` to Python package `multivac_rsi`.
This is a **clean-cut rename**: there is no compatibility shim forwarding the old package name, no legacy command aliases, and legacy entry-point groups are no longer read.
Outside historical records, this page is the only document in the repository that still mentions the old name, detailing everything you need to update across your configurations, plugins, scripts, and machines.

## 1. Reference Mapping

| Item | Old | New |
|---|---|---|
| Import / module path | `rsiplat.x.y` | `multivac_rsi.x.y` |
| Distribution package (`pip`, `dependencies`) | `rsiplat` | `multivac-rsi` |
| Wheel filename | `rsiplat-0.1.0-py3-none-any.whl` | `multivac_rsi-0.1.0-py3-none-any.whl` |
| Agent commands | `rsiplat lease …`, `rsiplat eval …` | `multivac-rsi lease …`, `multivac-rsi eval …` |
| Operator commands | `rsiplat-run`, `rsiplat-images`, `rsiplat-monitor` | `multivac-rsi-run`, `multivac-rsi-images`, `multivac-rsi-monitor` |
| `python -m` invocation | `python -m rsiplat.run_config`, etc. | `python -m multivac_rsi.run_config`, etc. |
| Entry-point groups | `rsiplat.task_evaluations`, `rsiplat.backends`, etc. (12 groups) | `multivac_rsi.task_evaluations`, `multivac_rsi.backends`, etc. |
| Bundled evaluation plugins | Distribution `rsiplat-evals-<name>`, module `rsiplat_evals_<name>` | `multivac-rsi-evals-<name>`, `multivac_rsi_evals_<name>` |
| Schema identifiers | `rsiplat.<name>.vN` | `multivac_rsi.<name>.vN` |
| Site profile directory | `~/.config/rsiplat/` | `~/.config/multivac-rsi/` |
| Environment variables | `RSIPLAT_*` | `MULTIVAC_RSI_*` (`RSI_*` unchanged) |
| Git config key | `rsiplat.siteprofile` | `multivac-rsi.siteprofile` |
| Skill files | `rsiplat-compute.md`, etc. (5 files) | `multivac-rsi-compute.md`, etc. |
| Container image labels | `rsiplat.assembly.{key,lock,base,run}` | `multivac-rsi.assembly.{key,lock,base,run}` |
| Local default image names | `rsiplat-agent-runner:full`, etc. | `multivac-rsi-agent-runner:full`, etc. |
| HTTP header (runs console) | `X-Rsiplat-Console` | `X-Multivac-Rsi-Console` |

## 2. Per-Machine Checklist

1. **Move the site profile directory**: `mv ~/.config/rsiplat ~/.config/multivac-rsi`. Afterward, inspect `site.json` and update any absolute paths under `credential_files` that still reference the old directory name. The `schema_version` inside `site.json` itself does not need to be changed (legacy schema versions remain readable there).
   Consequence of skipping this step: both the platform and `scripts/site_leak_check.py` **refuse to proceed** and print this exact `mv` command—they will never silently fall back as though no local site profile existed.
2. **Rename environment variables** (in shell profiles, CI pipelines, and git hooks). The following 8 user- or site-configured variables are **explicitly rejected** if still set under their legacy names:

   | Old | New | Read by |
   |---|---|---|
   | `RSIPLAT_SITE_PROFILE` | `MULTIVAC_RSI_SITE_PROFILE` | Site profile lookup and leak check |
   | `RSIPLAT_RJOB_SSH_IDENTITY` | `MULTIVAC_RSI_RJOB_SSH_IDENTITY` | SSH identity for the `rjob` backend |
   | `RSIPLAT_RJOB_SSH_USER` | `MULTIVAC_RSI_RJOB_SSH_USER` | SSH username for the `rjob` backend |
   | `RSIPLAT_SSH_DIR` | `MULTIVAC_RSI_SSH_DIR` | Key directory for Agent-side commands |
   | `RSIPLAT_SOCKET_DIR` | `MULTIVAC_RSI_SOCKET_DIR` | Socket directory for sub-runs |
   | `RSIPLAT_DETACHED_SESSIONS` | `MULTIVAC_RSI_DETACHED_SESSIONS` | Detached-session toggle |
   | `RSIPLAT_DETACHED_POLL_S` | `MULTIVAC_RSI_DETACHED_POLL_S` | Detached-session polling interval |
   | `RSIPLAT_DETACHED_INACTIVITY_S` | `MULTIVAC_RSI_DETACHED_INACTIVITY_S` | Inactivity timeout for detached execution |

   Two variables injected by the platform into leased worker processes were also renamed: `RSIPLAT_LEASE_ID` -> `MULTIVAC_RSI_LEASE_ID` and `RSIPLAT_ROLE` -> `MULTIVAC_RSI_ROLE`. These are not rejected (both ends run the same platform snapshot), but any custom training or inference scripts reading them must update to the new names. The reserved policy prefix likewise changed from `RSIPLAT_` to `MULTIVAC_RSI_`.
3. **Update the git config key** (only needed in checkouts where it was explicitly set):
   `git config multivac-rsi.siteprofile "$(git config rsiplat.siteprofile)" && git config --unset-all rsiplat.siteprofile`
4. **Rebuild container images**. Because the CLI commands invoked by an Agent come from the wheel installed inside the image, **every image that hosts an Agent session must be rebuilt with the new wheel**: `agent-runner` itself, plus task images layered on top of it (`docker/aisle_tasks/`, `docker/cpu_tasks/`). Unrebuilt images are **rejected** when starting a session with the error `"this agent-runner image predates the rename"`. Images containing only evaluation or training frameworks without a baked platform wheel (framework images, vLLM, evaluator images) are unaffected because platform runtime code is staged into them dynamically at execution time.
5. If the old package was ever installed locally via `pip install`, uninstall it (`pip uninstall rsiplat`); local host installation was never recommended in the first place (see `docs/KNOWN_ISSUES.md`).

## 3. Updating Your Configs, Plugins, and Scripts

* **Run configurations**: update `schema_version` to the new namespace, and update any module paths referenced in config (`rsiplat.loop_operations.…:fn`, `rsiplat_evals_…`) to their new names. Configs carrying legacy `schema_version` values are rejected with an error stating the expected identifier. All bundled examples in the repository have already been updated.
* **Custom plugins**: list `multivac-rsi` under `dependencies` in `pyproject.toml`; register entry-point groups under `multivac_rsi.<group>` (plugins registered under legacy group names **will not be discovered** and will not raise an error—the sole place where failure is silent, because Python packaging gives the platform no way to know an unrecognized third-party group was meant for it); change imports to `import multivac_rsi`; and update `api_version` / `backend_api_version` declarations on plugin classes to the new namespace. All 8 bundled `rsiplat-evals-*` plugins have been renamed to `multivac-rsi-evals-*` with no forwarding shims.
* **Training or inference scripts reading `RSIPLAT_LEASE_ID` / `RSIPLAT_ROLE`**: update variable names to `MULTIVAC_RSI_LEASE_ID` / `MULTIVAC_RSI_ROLE`.
* **External scripts matching by name**: process names, CLI names, image labels, and runtime staging paths such as `/opt/rsiplat-runtime-*` have all changed; refer to Section 1.

## 4. Runs Started Before the Rename

* **Readable**: run directories from AC002 and earlier render normally in the Monitor, runs console, result summaries, and audit tools. Legacy schema identifiers are recognized through a single isolated lookup table in `src/multivac_rsi/legacy_identifiers.py`, keeping legacy strings out of the rest of the codebase.
* **Cannot be resumed, taken over, forked, or controlled with post-rename tools**: their frozen run configurations reference module paths that no longer exist. Post-rename tools **reject such requests up front with an explicit explanation** rather than failing mid-operation. To operate on a pre-rename run, invoke the platform snapshot captured when that run started (`agent.worker.runtime_source_root` inside its `control/run_config.json`); to continue the research itself, launch a new run.
* **Pre-rename controllers still running live**: storage reclamation continues to recognize active pre-rename controllers and will never delete directories currently in use. Stop them using their own runtime snapshot or by sending `SIGTERM` directly to the controller process.
* Locally assembled pre-rename images (carrying `rsiplat.assembly.*` labels) are no longer treated as reusable cache hits and will be reassembled automatically; old images can be located and pruned via `docker images --filter label=rsiplat.assembly.key`.

## 5. Where the Old Name Still Appears

Across the entire repository, `rsiplat` remains in only four places—an invariant enforced automatically by `tests/test_one_cut_rename.py`:

1. **Immutable historical records**: `docs/development_records/`, `docs/evidence/`, `docs/progress/`, `docs/superpowers/`, `artifacts/`, `examples/**/development_records/`, `docs/REPOSITORY_AUDIT_20261011.md`, and the verbatim AC002 and AC001 entries in `docs/RELEASE_NOTES.md`.
2. **The legacy-identifier recognition table**: `src/multivac_rsi/legacy_identifiers.py` and its unit tests, plus three lines marked `legacy-name` inside `scripts/site_leak_check.py` (which must run standalone without importing the package and therefore carries an inline copy verified by tests to stay identical to the table).
3. **This migration guide**.
4. **Pre-existing remote container image names**: `{site:user_images}:rsiplat-…` and `{site:registry}/rsiplat-agent-runner@sha256:…` in example configurations. Those strings refer to images already pushed under those tags in private registries—renaming the string in config would not rename the remote registry artifact; **adopt new tags the next time each image is rebuilt**.
