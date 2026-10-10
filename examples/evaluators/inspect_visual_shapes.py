"""Native image input example; protected fixture, policy-file candidate."""
import base64
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message


@task
def visual_shapes(candidate: str):
    image=Path(__file__).with_name('visual_shapes.png').read_bytes()
    image_uri='data:image/png;base64,'+base64.b64encode(image).decode('ascii')
    return Task(dataset=[Sample(id='shapes-1',input=[ChatMessageUser(content=[
        ContentText(text='How many distinct colored shapes are in this image? Return only the integer.'),
        ContentImage(image=image_uri,detail='high')])],target='2')],
        solver=[system_message(Path(candidate).read_text(encoding='utf-8')),generate()],
        scorer=match(),metadata={'split':'test'},message_limit=4)
