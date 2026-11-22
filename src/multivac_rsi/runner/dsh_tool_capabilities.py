"""Optional SDK tool schema projection; never changes execution permissions."""
import hashlib
import json
from pathlib import Path


def standing_tool_patch(profile, mode, withheld=()):
    """``withheld``: tools another policy removes from the agent, which this one must not re-register.

    The policy re-registers each tool that has escalation fields in the
    agent's own scope, and DSH keeps scoped registrations visible through any
    ``tools.restrict`` mask. In aisle-pka-smoke-20261117c that put ``write`` and
    ``edit`` back in front of a ``shell_with_read`` Agent.
    """
    if mode == 'native':
        return None
    if mode != 'disabled':
        raise ValueError('DSH escalation fields must select native or disabled')
    withheld = sorted(set(withheld))
    if any(not isinstance(name, str) or not name for name in withheld):
        raise ValueError('withheld DSH tools must be tool names')
    module = Path(__file__).with_suffix('.mjs').resolve(strict=True)
    identity = hashlib.sha256(module.read_bytes()).hexdigest()
    config = {'mode': mode, 'module_sha256': identity}
    if withheld:
        config['withheld'] = withheld
    data = (json.dumps([{'insert': [{'id': 'multivac-rsi-standing-tool-policy', 'name': str(module),
        'config': config}]}], sort_keys=True)+'\n').encode()
    directory = Path(profile)/'runtime_patches'; directory.mkdir(parents=True, exist_ok=True)
    path = directory/('standing-tools-'+hashlib.sha256(data).hexdigest()[:16]+'.json')
    try:
        with path.open('xb') as stream: stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError('DSH standing tool configuration changed during the session')
    return path
