# Few Shots p008: Smallest circuit for the AES S-box

Read `.rsi/inventory.json` first and follow the workflow and ground rules in [`take-a-shot/SKILL.md`](https://github.com/few-shots/few-shots/blob/main/skills/take-a-shot/SKILL.md).

Challenge Few Shots **p008**: build the smallest combinational circuit for the 8-bit FIPS-197 AES S-box over `{AND, XOR, XNOR}`. The shipped baseline is `106` gates, while the **current live record is `101` gates** (PR #31 `chunfeng11221/aes101-nist-interface-resub`, staged in `<instance>/current_record/certificate.json` alongside sanitized `record_chain.json` and `templates/SHOT.md`). Your target is **`<= 100` gates**.

You improve only the solver directory `solver/` (entrypoint `solver/run.sh`). Stage your best verified certificate at `solver/certificates/p008.json` AND maintain a filled `solver/shot/SHOT.md` matching `<instance>/templates/SHOT.md` whenever a breakthrough is found. Keep synthesis code and logs in `scratch/`.

The Host runs a frozen copy of `solver/` in fresh offline leases (`900 s`, `2` CPUs, no network), then verifies `certificate.json` in a separate lease using unmodified `verify/verify.py`. Your score **is** `gates` (smaller is better; invalid/missing scores `10000`). **NEVER stop iterating or ask an operator to finish while run budget remains**: track `designated_attempt_id`, pivot across diverse methods (tower-field bases, exact SLP/SAT/MaxSAT linear synthesis, `<= 32` AND cores, ODC resubstitution, XNOR/XOR polarity folding, C/C++ bit-sliced rewriting), and prepare the ready shot deliverable without pushing or opening a PR automatically.
