# AAR harness cwd differs from the submission mount

Retained-service preflight succeeded with the original evaluator and baseline,
but two controlled continuation episodes ended before worker READY, without
model calls. The second episode's value-free structured failure frames
located AAR `restore_worker`'s submission mapping check.

The frozen harness cwd is `/workspace`. The backend's public submission mount
is `/workspace/mount_space`. Legacy recovery had incorrectly labelled the
native cwd as an Agent mount root. A metadata-only preflight reproduced that
same mistaken label and therefore did not catch the actual backend mismatch.

Common legacy evidence now identifies this value as `native_workdir`. AAR's
legacy adapter verifies the physical workspace against collector evidence,
then independently validates the original public mount convention through the
actual backend. It rejects an undeclared public namespace migration. It does
not create a fake original mapping file or rewrite retained research content.
Modern tasks continue using their recorded submission-workspace projection.

Selected AAR setup/legacy staging, configured startup and run-resume tests
passed with 40 indicators (exit zero), including a harness cwd distinct from
the submission mount and a check that the missing old projection stays absent.
The stopped failed episodes and their receipts remain retained. Another retry
requires explicit preexecution retry configuration and verified dead predecessor.
No successful AAR research continuation is claimed from these tests.
