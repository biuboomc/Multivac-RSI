"""The committed examples as a launch sees them: ``{site:NAME}`` filled from the template site profile."""
import json
from pathlib import Path

from multivac_rsi.site_profile import bind_values

ROOT = Path(__file__).resolve().parents[1]
SITE = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))


def example(path) -> dict:
    """The example config at ``path`` with the template site's values."""
    return json.loads(bind_values(Path(path).read_text(encoding="utf-8"), SITE))


def site_patch(path) -> dict:
    """A merge patch that fills the site values of the example at ``path``.

    ``RunConfig.load(path, overlay=site_patch(path))`` keeps resolving relative
    paths against the example's own folder."""
    def changed(raw, bound):
        if not (isinstance(raw, dict) and isinstance(bound, dict)):
            return bound
        # Keys can hold site values too (an image keyed by its reference): drop the unbound key.
        patch = {key: None for key in raw.keys() - bound.keys()}
        patch.update({key: changed(raw.get(key), value) for key, value in bound.items() if raw.get(key) != value})
        return patch
    return changed(json.loads(Path(path).read_text(encoding="utf-8")), example(path))
