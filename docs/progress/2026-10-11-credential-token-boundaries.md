# Credential token boundaries and the AAR false positive

Fixed private collectors established that the two AAR `sk_token` detections
were the exact public term `task-selected` in JSON text fields. This term is
also present in the platform's reviewed-action and AAR evaluator code. There
were no separate token-boundary occurrences. Only controlled term counts
were returned; unknown matched text was not exported.

The native checkpoint guard, audit redactor and audit verifier now share
credential shape patterns. `sk-` requires a token start rather than the end
of an ASCII word, so public words such as `task-selected` remain intact.
Known credential matching still operates anywhere in a string, including
inside a word. Bearer detection retains its existing policy.

Shape and known-value validation also inspect parsed JSON strings and keys.
This prevents JSON Unicode escaping from hiding a token or its boundary.
Audit export redacts credential-bearing dictionary keys as well as values.
Checkpoint export still rejects detected credentials and never redacts its
exact native bytes. These lexical checks are not a replacement for hard
credential/runtime isolation.

Local checkpoint diagnostics, checkpoint and native trace contracts passed
with 39 pass indicators and one platform skip (exit zero). Coverage includes
public words, standalone tokens, delimiter-embedded tokens, non-ASCII token
context, embedded known values, JSON-escaped tokens and sensitive keys.
The first focused invocation referenced a nonexistent retention test file
and ran no tests; the actual selection used the three existing test files.

This change is not yet evidence of successful AAR research continuation.
Next: publish an immutable runtime, collect and validate the original exact
session, preflight frozen evaluator/reviewer/executor identity and cumulative
budget, then continue the Agent through the explicit native resume path.
AI4AI's existing Formal evaluation uses its original deployed runtime.
