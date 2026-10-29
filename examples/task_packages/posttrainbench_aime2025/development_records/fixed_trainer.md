The adapted starter is `scripts/posttrain_minicpm_sft.py`. It requires an explicit
`--data` JSONL with nonempty `prompt`/`answer` strings; missing/invalid data fails
before model loading. It never chooses built-in arithmetic samples. Learning
rate, steps, length, rank, alpha, target modules, dropout and seed are CLI
configuration. The defaults describe this task's LoRA helper, not Kernel rules.

It snapshots every supplied row once, records the exact data hash, actual
tokenized-input hash and consumed indices/steps, then merges full weights into
`final_model`. Default one-step use remains a smoke; a saved checkpoint or data
hash is not a complete epoch or paper reproduction. It retains full-sequence loss
and configured truncation, and does not implement the free-form Agent recipe's
prompt masking/gradient accumulation. Agent methods may replace this helper.

The receipt no longer asserts `aime2025_data_used=false` without checking the
provided data. Data exclusion needs a separate protected task audit. These
receipts are helper observations, not independent or signed execution evidence;
the evaluator still validates/fingerprints the submitted complete model.
