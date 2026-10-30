# Few Shots p008: Smallest circuit for the AES S-box

Read `.rsi/inventory.json` first, then `agent_protocol.md`, then the problem's own `PROBLEM.md`
before writing a certificate. Every gate saved in the AES S-box is saved in every hardware AES implementation.

One open problem, one metric: gates, where smaller is better. Your score **is** that number: no
record is configured and none is handed to you. The problem's own official verifier is in the
instance directory and you can run it as often as you like.

You improve only the program in `solver/` (entrypoint `solver/run.sh`), but what counts is the
certificate it writes: a better one kept in `solver/certificates/p008.json` is the main path, and
searching for it during your own development time is the intended way to find it. The Host runs a
frozen copy in a fresh offline lease, then a separate lease runs the official verifier on whatever came
back, so your code never shares a unit with the verifier that judges it. A complete run needs a matched
baseline-solver evaluation, feedback-driven attempts within the stop policy and the final evaluation of
the baseline and the selected attempt.

Where this problem actually stands is published, and **you have network access** — look it up and
decide for yourself what beating it would take. The instance's `record.json` holds the value from the
day the task was packaged and may be out of date; it is not what you are scored against. An invalid or
missing certificate scores 10000, which no valid certificate reaches, so keep it valid.
