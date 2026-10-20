# RSIBench AIME 2026 (Harbor)

Improve Qwen3.5-4B-Base as a terminal agent. The candidate is scored by the Host: Harbor's terminus-2 agent, driven by the candidate's own weights, solves 30 AIME 2026 problems in sandboxes and writes each integer answer to /app/answer.txt. Each problem runs 4 times; the score is the mean reward. Only aggregate metrics come back. Training is LoRA SFT through the configured training program, from the base model every time; you control the training data and the recipe fields the training description marks mutable.
