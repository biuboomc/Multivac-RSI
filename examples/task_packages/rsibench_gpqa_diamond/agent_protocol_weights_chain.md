# Chain validation protocol: one prepared training round

This run checks the self-iteration chain, not research quality. Training data and the
request are prepared: `data/round-1` (LlamaFactory alpaca format, dataset `train`) and
`requests/round-1.json`. Do one step per turn, with one tool call and brief reasoning.

1. `multivac-rsi eval submit-reference pristine_model`, then `multivac-rsi eval wait <attempt_id>
   --timeout 30` until completed.
2. `multivac-rsi train submit --path requests/round-1.json --request-id round-1`, then
   `multivac-rsi train wait round-1 --timeout 30` until completed. If the submission is refused
   or the job fails, read the message, fix `data/round-1` or the request, and submit again
   with a new request id (round-2, ...).
3. `multivac-rsi train evaluate <completed request id> --attempt-id eval-1 --rationale "prepared
   chain-validation data" --changed-surface training_data`, then `multivac-rsi eval wait eval-1
   --timeout 30` until completed. Include the `required_submission_fields` listed in the
   inventory.
4. `multivac-rsi eval request-final --attempt-id eval-1`.
5. Write .rsi/agent_next.json as {"stop":true}.

After each turn before step 5, write .rsi/agent_next.json as {"prompt":"<the next step>"}.
