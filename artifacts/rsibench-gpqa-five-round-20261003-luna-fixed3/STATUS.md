# GPQA fixed3 — incomplete run

Remote run: `/mnt/shared-storage-user/account/rsi/gpqa-five-round-20261003-luna-fixed3`.

The worker-resident Agent requested, connected to, and released TRAIN lease `lease-e6f62bcc5735`. The fixed trainer returned exit code 0 and produced `self/candidate_r1`.

The Host recorded submission method `att-0a26e4535d`, but no completed HEVAL result. The final gate response was `lease lease-5ee5c10d64f4 reached terminal state KILLED before READY`. The ledger records gateway shutdown; this is an infrastructure failure, not a benchmark score. The CPU Agent rjob `rsi-20261003-040634-090028-95973408` was confirmed `Stopped`; no job was deleted.

The launch passed `--timeout 21600`. Earlier commentary incorrectly inferred a two-hour overall deadline from an older run's timestamp. Silent SSH output and old local snapshots alone did not establish that this run had timed out or that the model was stuck.

The following attempt (`fixed4`) uses a detached Host runner and the corrected image repository `project-gpu` for both TRAIN and HEVAL. It is a new run; its results must not be combined with fixed3 or fixed as one five-round session.
