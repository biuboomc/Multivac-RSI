# AAR evaluator mailbox and independent rerun

The diagnostic AAR run `aar-20261010-aed0739602` failed its native baseline
before scoring. Three HEVAL attempts recorded `PermissionError` while the
worker tried to traverse the Host-owned `judge_mailbox/requests` directory.
Its immutable source and failed evidence were left in place.

Platform commit `dca09f17201398c84bcbf92a927825ac38f9031c` and AAR branch
commit `e050c109a64444a54347f173a5084ed5d9101a4e` split mailbox setup
between Host and worker. Host creates the isolated root at `0711`, requests
at `1733`, replies at `0711`, and Host-only claims at `0700`; the worker only
validates those directories. Request and reply files use `0644` to cross the
UID boundary. The enclosing run remains `0700` and the mailbox is mounted
only into the private evaluator worker. Selected AAR tests passed locally.

The fixed ROLL image completed a 0-GPU GPFS probe under
`runs/aar-mailbox-probe-20261010-5503642c95`. Worker UID 0 wrote a request;
Host UID 10250 read it. The probe rjob succeeded, and its evidence is in
`operator_verification/mailbox_probe.json`. This establishes the specific
cross-UID request path, not a seven-benchmark score or full judge round trip.

New versioned snapshots are indexed in
`source/source_archives/SOURCE_INDEX_20261010_v23.json`. The installed runtime
`source/runtime/platform/platform-dca09f1-lf-installed` was built from the
Git archive; its AAR implementation files are byte-identical to the source
snapshot. An earlier wheel built from the Windows checkout differed in line
endings and was not used for a run.

The first independent fixed-source run, `aar-20261010-e3d970c79e`, ended
before Agent worker readiness because its launcher shell did not load the
cluster's `/etc/profile.d/ssh-init.sh`; rjob reported that it was outside a
kubebrain environment. It contains no benchmark score. A second run,
`aar-20261010-09c07e3d77`, was launched with that environment and acquired
its Agent lease. The Agent submitted a baseline HEVAL itself. The HEVAL rjob
was running at the last check; no native score or candidate is claimed yet.
The native evaluator subsequently crossed the former failure point and used
the Host judge service: 20 replies had completed in the live mailbox at the
latest read-only check. The evaluation remained running, so this verifies
real request/reply transport but still does not establish a baseline score.

The separate fresh Gödel run `godel-20261010-bb68a8a4a1` completed its
reference evaluation at GPQA accuracy 1.0 and DROP F1 0.8845828125. One
candidate failed when Gemini blocked a solver prompt; a later candidate was
still running. This is not a final Gödel result.
