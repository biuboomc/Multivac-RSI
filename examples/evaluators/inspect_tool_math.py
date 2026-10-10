"""Small native Inspect tool task; protected task, Agent-authored policy file."""
from pathlib import Path
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message, use_tools
from inspect_ai.tool import tool


@tool
def add():
    async def execute(a: int, b: int) -> str:
        """Add two integers.

        Args:
            a: First integer.
            b: Second integer.
        """
        return str(a+b)
    return execute


@task
def tool_math(candidate: str):
    return Task(dataset=[Sample(id='addition-1',
        input='Use the add tool to calculate 17 + 19. Return only the integer answer.',target='36')],
        solver=[system_message(Path(candidate).read_text(encoding='utf-8')),
                use_tools(add()),generate()],scorer=match(),
        metadata={'split':'test'},message_limit=8)
