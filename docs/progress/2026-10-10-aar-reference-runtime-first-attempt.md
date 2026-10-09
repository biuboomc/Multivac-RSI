# First live AAR reference attempt

The configured AAR task package passed an installed-wheel `rsiplat-run --check`
and Host-only source/suite preflight. The pinned ROLL image's 0-GPU probe used
Python 3.12, found the selected ML modules, and wrote into a Host-owned 0700
judge mailbox. A second 0-GPU probe imported both the platform native worker
and the original `aar.eval_pod.run_eval`; both probe jobs were observed Stopped.

`runs/aar-20261010-26e8ed79da` never started an Agent: its external launcher
created a receipt before the platform's fresh-directory check. The failure
and diagnosis remain in that run. The launcher was corrected to write its
receipt only after `control/run_config.json` appears.

In `runs/aar-20261010-75b67057ec`, the main Agent worker is live. The Agent
called `eval.submit_reference`; two Host HEVAL jobs were allocated, entered
Running, and were subsequently released. Both baseline evaluation handles
ended with a private infrastructure failure before producing a native receipt.
There is no measured matched baseline, approved method, TRAIN output, AAR
candidate or score. The installed version used by this live run retained only
the safe failure category, so it cannot yet identify the failing native
command. The worker import probe rules out a missing top-level import but not
input/model validation, GPU inference, judge RPC or another runtime error.

A separate cross-UID mailbox probe found a real permission defect: the root
worker's 0600 request was unreadable to the `account` Host process. The
request is now created atomically as 0644 inside a Host-owned 0700 mailbox
and 0700 run; Host replies remain 0600. A dummy root-owned 0644 file was
readable by Host on GPFS, whereas the same file at 0600 was denied. Linux
transport tests cover the request mode. This fixes a later judge RPC barrier,
but does not prove that it caused the already-observed early worker failure.

The next source snapshot `platform-5c0a7b6` and installed wheel now retain
worker exit code and bounded stdout/stderr in a 0600 Host-only file while
keeping Agent feedback generic. The current run keeps its original immutable
snapshot. Do not restart it based on an observation timeout; wait for its
controller and evaluation handles to become terminal before a new independent
diagnostic run.

The later diagnostic run `aar-20261010-aed0739602` exposed the next precise
failure: both native workers exited before scoring because the worker UID could
not traverse the Host-owned `0700` judge-mailbox `requests` directory on GPFS.
The source fix gives only the isolated mailbox root and reply directory search
permission (`0711`), makes requests write/search with the sticky bit (`1733`),
and keeps Host-only claims at `0700`. The worker now validates the pre-created
mailbox without creating or changing its modes. Request and reply files are
`0644` so the distinct Host and worker UIDs can exchange them; the enclosing
run remains Host-private (`0700`). Selected local AAR tests passed. A fresh
immutable snapshot and live cross-UID HEVAL run are still needed to prove the
GPFS behavior and reach a native score.
