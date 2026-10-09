# Driver runtime role and network contract

Gödel's first configured real run retained native traces but never reached tools:
the shared CPU starter allocated Role.WORKER, whose configured network is NONE.
The driver could reach neither its API nor the TCP Gate. SDK retries report
TRANSPORT; the later progress query failed as a consequence. This is a transport
configuration failure, not evidence of Gemini capability or a benchmark result.
The original snapshot/run/native archives remain unchanged.

Configured startup now selects `agent.worker.role`, default `agent`, from the
existing role policy. Driver and researcher identities are separate. Offline
solver/TRAIN/INFER policies are not promoted or rewritten. The current provider
and TCP Gate transport requires OPEN; unsatisfied roles fail before gate/lease
allocation. Restricted egress transports need explicit future capability support.
Role.AGENT remains Host-owned and sealed from Agent lease control. Legacy direct
CPU helper callers retain the default WORKER role; callers may select AGENT.
Monitor records the effective role. GPU count remains zero for the driver.

Validation: Windows43 passed, two Unix cases skipped, one symlink-permission case
deselected after its WinError1314 failure. The selected related Linux tests,
installed package check and a new real connected Agent run are still required.
Do not change driver models to work around this network failure.
