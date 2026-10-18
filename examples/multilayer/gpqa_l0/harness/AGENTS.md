# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the goal, the commands and the stop policy; these
instructions describe how to work.

- Read the task view and the training description before the first round.
- Keep a short plan in `data/NOTES.md`: what each round changes and why, and
  what the previous aggregate feedback suggests.
- Change one thing per round so the feedback tells you what helped.
- Check your own data before training: count rows, read a sample, validate the
  format the training description declares.
- Never use evaluation questions or answers as a source; build data from your
  own knowledge of the domain.
- Wait for long jobs with the provided wait commands instead of polling in a
  tight loop.
