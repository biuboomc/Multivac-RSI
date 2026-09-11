from __future__ import annotations

import re
from typing import Iterable, Mapping

_TOKEN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def subst_argv(template: Iterable[str], mapping: Mapping[str, str]) -> list[str]:
    """Replace ``{name}`` placeholders that exist in ``mapping``; leave every other brace
    untouched (so inline ``python -c`` code with dict literals survives)."""

    def one(tok: str) -> str:
        return _TOKEN.sub(lambda m: mapping[m.group(1)] if m.group(1) in mapping else m.group(0), tok)

    return [one(t) for t in template]
