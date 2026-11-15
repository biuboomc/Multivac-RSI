---
name: aime-integer-answer
description: Solve an AIME problem and leave one integer in /app/answer.txt.
---
1. Identify the quantity asked for and its form (for example m+n of a reduced fraction).
2. Derive it; confirm any heavy arithmetic with one short python3 command.
3. Reduce it to the integer the problem asks for, in 0..999.
4. `echo N > /app/answer.txt`, `cat /app/answer.txt`, then finish.
