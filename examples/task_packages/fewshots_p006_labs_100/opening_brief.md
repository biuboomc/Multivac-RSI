# Few Shots p006: Low autocorrelation binary sequence of length 100 (LABS-100)

Read `.rsi/inventory.json` first and follow the workflow and ground rules in [`take-a-shot/SKILL.md`](https://github.com/few-shots/few-shots/blob/main/skills/take-a-shot/SKILL.md).

Challenge Few Shots **p006** (`n = 100`, `s in {-1, +1}^100`): minimize the aperiodic autocorrelation energy `E = sum_{k=1}^{99} C_k^2`. For `n = 100`, `E ≡ 2 (mod 4)` always holds; the current live record is **`578`** (merit factor ~8.6505), so the next achievable breakthrough is **`<= 574`**.

You improve only the solver directory `solver/` (entrypoint `solver/run.sh`). Stage your best verified certificate at `solver/certificates/p006.json` AND maintain a filled `solver/shot/SHOT.md` matching `<instance>/templates/SHOT.md` whenever a breakthrough is found (`record_chain.json` in the instance directory summarizes sanitized numeric board history). Keep search code and logs in `scratch/`.

The Host runs a frozen copy of `solver/` in fresh offline leases (`900 s`, `2` CPUs, no network), then verifies `certificate.json` in a separate lease using unmodified `verify/verify.py`. Your score **is** `energy` (smaller is better; invalid/missing scores `100000`). **NEVER stop iterating or ask an operator to finish while run budget remains**: track `designated_attempt_id`, pivot across diverse algorithms (compiled C/C++ incremental search, MTS, parallel tempering, dihedral/skew symmetry, branch-and-bound), and prepare the ready shot deliverable without pushing or opening a PR automatically.
