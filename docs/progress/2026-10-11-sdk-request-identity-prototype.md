# Actual SDK request hooks and retry identity

Installed DeepSeek Harness0.1.5rc1 exposes public agent/request coordinates and
llm/stream session/provider/model routing. Actual probe
`sdk-identity-hook-probe-20261011-dbf99a986e` completed two scripted-model turns:
turn1/step1 and turn2/step1. Static provider headers alone cannot represent these
independent requests. A separate opt-in client prototype scopes standard fetch
using public middleware/AsyncLocalStorage and derives an identity per coordinate.
No Kernel model/vendor/benchmark branch or automatic activation was introduced.

Current prototype run `sdk-identity-hook-probe-20261011-e8ed8a8791` completed both
turns with a controlled first HTTP503. Native request hooks repeated turn1/step1
on retry. The first two HTTP attempts carried the identical ID and exact payload
digest; turn2 carried a distinct ID. This is installed SDK/live retry behavior,
not a fake SDK or mere unit test. The upstream model itself was scripted, so
paid_model_calls=0 and research_acceptance=false. No GPU resource was allocated.
Module SHA256 `3fb99b886d17064fe9a317a8fc456a90a763a3af72d206c02c922d071f674949`.
Every successful later probe froze its module in its own run before launch.

Failures remain separately retained:

- ab15f8af76 used an incorrect patch directive; absence of a hook file did not
  prove hook unavailability. Its early report did not preserve request counts.
- 32c22e2655 failed plugin dependency declaration before model requests.
- ce25446e7d used retry timing keys from a different source revision; installed
  provider schema rejected them before requests. Minimal native mode:always
  was used only in the bounded fixture where just the first response fails.

Later successful retry817b58fb1e was retained; e8ed8a8791 additionally scopes
the selected provider and validates endpoint/header configuration. No global
SDK package was modified, and no user experiment was reset or resumed.

Generality review: logical admission/accounting stays in the common transport;
SDK event/fetch details stay in a client extension. Other clients implement the
same header/namespace contract independently. Coordinate identity is only as
strong as verified SDK persistence and trusted extension placement; it does not
attest arbitrary client behavior or authorize replayed tool effects.

Still open: actual cold-restore coordinate preservation, combined budget proxy
refusal without SDK retry loops, completed response replay, tool-effect dedup,
auxiliary/multisession/Responses support and production request bounds. Separate
proxy tests prove no redispatch for supplied identical IDs; this probe directly
uses its fixture endpoint and must not be represented as combined production
closure. The full platform goal and five-task final acceptance remain active.
