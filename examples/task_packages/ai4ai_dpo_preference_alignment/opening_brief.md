# AI4AI DPO preference alignment

Improve a fixed MiniCPM5-2B policy with the pinned UltraFeedback preference pairs. You may edit the training method's source code, including its objective, schedule, weighting and adapter configuration. Submit a UTF-8 Git patch of source files with `rsiplat eval submit-attempt --kind code --path candidate.patch`.

The Host applies your patch to a clean training image, restarts from the fixed model, trains with the same budget, and evaluates the public 128-row IFEval proxy. Read aggregate feedback before revising the method. The Host runs Formal once on the selected patch, with the full 413-row IFEval projection; the remaining 285 rows are never in the Agent workspace. Do not submit weights, copied data, evaluator code, or a precomputed answer file.

The adapted MiniCPM baseline must be measured under the same budget. The original paper's Zephyr/Mistral score is not a valid MiniCPM baseline. Technical completion requires a real offline receipt and verified source/data/model provenance. A positive research result additionally requires improvement over that matched baseline.
