"""Target inference extension contract; independent of the research Driver."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class InferenceCapabilities:
    name: str
    input_types: frozenset[str]
    asynchronous: bool = False
    serving: bool = False

    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip():raise ValueError('inference name is required')
        if isinstance(self.input_types,str) or not self.input_types or any(not isinstance(item,str) or not item.strip() for item in self.input_types):
            raise ValueError('inference input types must be declared names')
        object.__setattr__(self,'input_types',frozenset(self.input_types))
        if type(self.asynchronous) is not bool or type(self.serving) is not bool:
            raise ValueError('inference capability flags must be boolean')


class InferenceAdapter(Protocol):
    def capabilities(self) -> InferenceCapabilities: ...
    def run(self, candidate, items, *, service, artifacts): ...
    def project_outputs(self, result, *, artifacts): ...
    def project_artifact(self, outputs, *, artifacts): ...
