# Native checkpoint rejection diagnostics

The AAR retained session was rejected by the existing credential guard. That
guard combines known credential equality and credential-shaped patterns;
its former generic error could not distinguish the two. Rejection does not
prove that a matched string is a valid API key.

`NativeCheckpointCredentialError` now provides only three safe diagnostics:
whether nonempty known credential inputs were supplied, whether one matched,
and which pattern families triggered (`sk_token`, `bearer`). No matched text,
credential hash, excerpt or other session content is attached to the error.
The error remains a `TraceEvidenceError`, preserves its original message,
and rejects exactly the same credential conditions. Exact native checkpoint
bytes are not redacted or migrated by this change.

Initial local test collection failed because the new guard test unnecessarily
imported optional `zstandard`. The test now isolates the post-decoding guard
without adding runtime dependencies. The new guard tests and existing native
checkpoint tests then exited zero, with 14 passing indicators:
`.venv/Scripts/python.exe -m pytest tests/test_native_checkpoint_diagnostics.py tests/test_native_checkpoint.py -q -p no:cacheprovider`.
This validates rejection metadata and existing checkpoint contracts, not a
new actual compression/runtime round trip or successful AAR recovery.

The next step is to expose these classifications through a fixed Host-only
collector and inspect AAR's retained source without exporting raw rejected
bytes. No AAR model call, training, evaluation or research restart was issued
for this diagnostic change. The AI4AI real Formal protocol is separate and
uses its already installed immutable runtime.
