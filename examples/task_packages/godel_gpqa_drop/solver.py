"""Initial CoT solver; a task Agent may replace this whole source file."""


def solve(task, model_call):
    prompt = ("Solve the task carefully. Explain your reasoning privately, then "
              "return only the final answer.\n\n" + str(task))
    return model_call(prompt)
