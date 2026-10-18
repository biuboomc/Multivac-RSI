---
name: synthetic-data
description: Build a synthetic multiple-choice training set for a small model and check it before training.
---
1. Decide the subjects and the difficulty the target model needs.
2. Write a generator script under `data/`; give each item a question, four
   options, one correct letter and a short worked reasoning.
3. Balance the correct letters across A–D and remove duplicates.
4. Render the items in the adapter's input format; validate a sample with a
   short script and record counts in `data/NOTES.md`.
