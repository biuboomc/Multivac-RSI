# Prepared inputs for the weights self-iteration chain check

`self_weights_gpqa_chain` validates the generation chain (managed MiniCPM Driver,
training, evaluation, promotion, next generation), not research quality. The
Agent submits this prepared round instead of authoring data.

- `data/round-1`: 64 synthetic arithmetic multiple-choice items in LlamaFactory
  alpaca format (dataset `train`), answer line `FINAL: X`. Generated with seed
  23; none come from GPQA.
- `requests/round-1.json`: the training request for that directory.
