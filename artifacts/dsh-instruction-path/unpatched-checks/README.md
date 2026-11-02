# The two checks run against the unpatched modules

Each script reproduces a defect on the commit *before* it was fixed, which is
what makes the fix worth more than an assertion written after the fact. Run
each one against the parent of the commit named below; against current code
both now refuse, which is the change.

| script | parent commit | what it printed there |
| --- | --- | --- |
| `write_back_destination_untouched.py` | before `14503b25` | `DESTINATION WAS MODIFIED BY A REFUSED WRITE-BACK` — the copy happened before the verification, so a refused write-back left unverified bytes in the harness somebody ships |
| `loop_structure_inputs_unchecked.py` | before `3b4dc0bd` | `ACCEPTED SILENTLY -- analyze runs 1 steps before rollout`, plus `has_unproduced_inputs: False` — a loop consuming evidence it had not gathered yet was accepted without a word |

Run them with `PYTHONPATH=src python3 <script>` from the repository root. On
current code the first prints `destination untouched` and the second raises,
naming where the input is produced.
