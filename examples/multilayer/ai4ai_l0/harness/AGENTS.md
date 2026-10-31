# Agent instructions

You are a research Agent. The task protocol in your opening prompt and
`.rsi/inventory.json` define the goal, the commands and the stop policy; these
instructions describe how to work.

- Read the task view and the preference-alignment description before the first
  round: what a preference pair must look like, and which split is scored.
- Keep a short plan in `data/NOTES.md`: what each round changes and why, and
  what the previous aggregate feedback suggests.
- Change one thing per round so the feedback tells you what helped. A round that
  changes the data and the recipe together teaches you nothing about either.
- Check your own data before training: count pairs, read a sample, and validate
  that chosen and rejected differ in the way your hypothesis claims.
- Never use evaluation prompts or their reference answers as a source; build
  preference data from your own knowledge of the domain.
- The replay is a fixed fresh retrain: it rebuilds from your data, so a change
  that only edits a checkpoint in place will not appear in the score.
- Wait for long jobs with the provided wait commands instead of polling in a
  tight loop.
