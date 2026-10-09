# Offline namespace loopback for library IPC

AIME offline-cache CPU prerequisite confirmed complete30-row task loading in
NetworkMode.NONE, but localhost TCP connect failed with errno101. The existing
launcher creates a fresh namespace without bringing up its loopback device.
Sysfs interface flags can describe the mounting namespace, so they cannot
replace an actual socket-connect check for the current network namespace.

An explicit Host `offline_loopback` policy enables only lo in the fresh namespace
before capability drop. Existing offline execution retains its default. Keep no external
interfaces/routes and all existing process/credential/filesystem boundaries.
Failure to initialize loopback rejects execution; never fall back to open mode.
This supports private IPC used by inference/evaluation libraries. No task, model,
library or scheduler name belongs in the shared implementation.

Verify ordering/fail-closed tests and real offline localhost connection plus
external-route absence. Existing running snapshots remain unchanged.

First actual setup attempt failed before research execution and its worker was
Stopped. The container's bootstrap capability requirements must be verified;
unit tests do not establish working loopback support for the current rjob image.

Actual bootstrap probe confirmed NET_ADMIN absent and ioctl failed with errno1.
The opt-in rjob option now adds NET_ADMIN only for offline worker initialization
and requests loopback setup before the existing capability drop. A fresh actual
worker loaded the frozen complete30-row Inspect task without external network,
connected localhost TCP, retained only lo/no external routes, and reported zero
effective/permitted/inheritable/ambient capabilities during execution. The
service-account/credential boundary also passed; prerequisite resources Stopped.
Windows47 related checks passed/1 skipped. This proves the IPC prerequisite,
not GPU model loading or an Agent-owned benchmark run.
