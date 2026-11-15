---
name: plan-output
description: Write the final plan as one valid JSON block that the task's checker accepts.
---
1. Copy the plan format from the brief, keys and nesting exactly.
2. Recipes: integers only, every component present, nothing else in the recipe, the total exactly as stated.
3. Count the entries; never exceed the budget, since one entry too many can fail the whole plan.
4. Keep any `reasoning` short.
5. Put the JSON in one ```json fenced block at the very end of the reply, with nothing after it.
