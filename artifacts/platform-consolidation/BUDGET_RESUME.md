# Budget resume verification

The shared budget gap is now covered by an explicit resume API:

- `Ledger(path, load_existing=True)` restores valid JSONL entries and ignores a
  partially written final line.
- `Budget.resume(...)` restores charged lease/GPU seconds, LLM tokens, lease
  count, and the persisted wall-clock start marker.
- `Host.create(..., resume=True)` wires both pieces together; default fresh
  runs remain unchanged.

`tests/test_budget_resume.py` covers usage restoration and partial-line
recovery. The focused platform tests and the full pytest suite passed in a
unique control-host temporary checkout of the source state committed as
`e2019f8`. The full suite retained four pre-existing skips for optional
Docker/RSIBench-Data dependencies.
