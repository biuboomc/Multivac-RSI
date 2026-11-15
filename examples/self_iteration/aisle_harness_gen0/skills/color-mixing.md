---
name: color-mixing
description: Plan open-loop recipes that bring a mixed sample close to a CIELAB target.
---
1. Read the target `lab` and each reagent's `lab`. L is lightness, a is green (-) to red (+), b is blue (-) to yellow (+).
2. Water is the lightest component; more water raises L and pulls a and b towards zero.
3. First estimate: choose volumes whose volume-weighted average of the reagent Lab values is near the target. Mixing is not linear, so treat this only as a centre.
4. Spend the budget around that centre: small, deliberate steps in the directions most likely to be wrong (more or less water; shifting between the two reagents that set the hue). Do not repeat a recipe.
5. With several targets per plate, plan each well for its own target; keep each well's variations independent.
