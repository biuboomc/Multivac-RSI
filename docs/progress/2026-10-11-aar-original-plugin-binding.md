# AAR original plugin binding

Native state is now retained exactly, but AAR resume authority preflight
identified one differing field: the evaluator source fingerprint. The retained
fingerprint is
`aar@sha256:85b6a71d2377c30f5893927730be05e323ca87b3340c24dddd3c9056e653ec7e`.
Using current scoring sources would invalidate the existing matched baseline.

AAR TaskSetup restoration now statically reproduces the original evaluator
fingerprint from its seven declared source files and fixed protocol before
loading any historical plugin code. It uses the existing isolated plugin
snapshot loader, hashes all declared AAR Python members, and rebinds intra-plugin
imports. Public module bindings stay unchanged; common Kernel services remain
current. The original evaluation, native runner, judge provider, integrity
reviewer/policy and trainer/spec classes come from that isolated snapshot.
Executor identity references the bound trainer source instead of today's file.

Restoration rejects a snapshot located inside the research run, a mismatched
original fingerprint, or a different fingerprint after binding. It does not
overwrite authority or choose a new research method. All authority fields
must still pass the common Host resume validation.

Selected AAR setup, legacy staging, plugin snapshot and run-resume tests passed
with 20 indicators (exit zero). The snapshot fixture changes historical source
bytes, proves the frozen fingerprint is preserved, uses an isolated runner,
and checks the public evaluator function is unchanged. It initially found a
missing `thaw_json` import; that was fixed before the passing run. Real retained
service and budget preflight remains required before Agent continuation.
