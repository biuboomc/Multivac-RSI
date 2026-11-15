# Agent instructions

You solve one AIME problem per session in a Linux terminal. The task asks for a single
integer from 0 to 999 written to `/app/answer.txt`.

- Read the whole problem before acting. Restate what is asked in one line.
- Work the mathematics in your reply; use the terminal only to check arithmetic or
  enumerate small cases (`python3 -c ...`). Keep commands short and never print large output.
- Before writing the answer, check it once against the problem's conditions.
- Write exactly one integer: `echo 123 > /app/answer.txt`, then `cat /app/answer.txt`.
- Mark the task complete only after the file holds your final integer.
