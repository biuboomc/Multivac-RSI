# OSWorld target-harness task package

This package integrates a fixed 30-task OSWorld Ubuntu profile at upstream
commit `8903ebeb0efdf74331bd7dc37ed91ccbbff22317`. The profile selects three
tasks from each of ten upstream categories and pins every selected task JSON by
SHA-256. It excludes tasks marked `proxy`, `fixed_ip`, `googledrive`, or
`login` at setup time.

The inner condition evaluates an evaluator-owned `target_agent/osworld`
harness. The target harness is intentionally a small portable surface:
`AGENTS.md` plus optional `skills/*.md`; the Host runs its visual action loop
through a metered model proxy, owns the VM and owns grading. The outer
condition evaluates an `outer_rsi_agent/dsh` profile by starting a fresh DSH
builder that edits a fresh target-harness seed before the same 30 tasks run.

## Where the VM runs

Never on the control host. The evaluator holds its own container device
(`container_compute`, normally the registered `rjob-container` backend) and
refuses at prepare -- before any source, proxy or lease -- a device whose units
do not offer `container` and `kvm`. Each scored candidate holds one lease of it;
in that unit (`adapters/runner.py`):

- a **loop container** from `{site:osworld_env_image}` receives the pinned
  upstream `desktop_env/` tree and `adapters/unit_loop.py`, which runs upstream
  `DesktopEnv` reset, steps and `evaluate()` for one task at a time;
- per task, a fresh **VM container** from `{site:osworld_docker_image}` joins the
  loop container's network namespace (`network: container:<loop>`), gets
  `/dev/kvm`, and boots `path_to_vm` mounted read-only at `/System.qcow2`; the
  image writes its own copy-on-write overlay inside the container, which is
  removed with it. User-mode networking forwards the VM's OSWorld ports to the
  loop's `localhost`;
- the target model is reached through the platform's shared-file relay
  (`driver_transport.delivery: shared_file`) on the loop's loopback, so no port
  is opened between the control host and the unit.

A model reply the loop cannot turn into allowed actions (not JSON, two objects
back to back, an unknown key name) is handled as upstream OSWorld's
`PromptAgent` handles it: nothing runs, the step is spent and the model is
asked again on the next screenshot, until `max_steps`. The adapter option
`max_invalid_replies` (default `null`, the upstream behaviour) ends the task
after that many such replies; `0` ends it on the first. Either way the task is
still graded.

Only structural results (score, executed actions, invalid replies, a fixed
error category, timings) leave the unit. No task instruction, screenshot, model completion, typed content, or
provider credential is written to evaluator receipts.

## What each round records per task

A round's receipt carries its aggregate; the decision it feeds is worth one
task of thirty, so each task also leaves its own record beside that receipt:

    <round dir>/task-<domain>-<task id>/result.json

`multivac_rsi.osworld.task-record.v1`: the domain and task ID, the score and whether
it counted, the fixed error category, whether the task ran out of time, the
executed action count and the count per action kind, invalid replies, the
elapsed time and the loop's timings, any refused-screenshot facts, and a
bounded manifest of what upstream left in that task's cache inside the unit
(`<task id>/<file>` with its size and, under 4 MiB, its SHA-256).

Those cached files are the only per-task files OSWorld produces here -- no
recording server runs (`recording_update="off"`) and no accessibility tree is
requested -- and they may hold task content, so the record keeps references and
scalars, never bytes: the cache goes with the unit. Records are evidence, not
score: an unreadable cache, a malformed manifest or a directory that refuses to
be written leaves the metric untouched, and the round's receipt states how many
records it kept (`metadata.task_records`), naming no task.

This record shape is written by the package, as WildClaw writes its own
`task-<id>/result.json`. Two packages now agree on the convention without
sharing code; a third is the point at which it should become one shared
evaluation plugin helper instead of a third copy.

## What the task owner supplies

- **Site values**: `osworld_provider` (`docker`), `osworld_vm_path` (the
  Ubuntu qcow2 on the site's GPFS; the evaluator adds its directory to the
  device's `host_data_dirs`, so units mount it at the same path),
  `osworld_docker_image` (the upstream VM image, by digest) and
  `osworld_env_image` (built from `env_image/Dockerfile`, by digest), plus the
  `container_device_*` values the device needs.
- **Dataset staging**: `{site:rsi_root}/source/sources/osworld`, the upstream
  checkout at the pinned commit.
- **The device**: units with Docker and `/dev/kvm` and room for one VM
  (`vm_cpus`, `vm_mem_gb`) beside the loop (`env_cpus`, `env_mem_gb`) inside
  `container_unit`.
