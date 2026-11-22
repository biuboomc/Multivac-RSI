"""AI4AI-specific filesystem adaptation over the common protected runtime API."""
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
from typing import Mapping
from types import MappingProxyType

from multivac_rsi.protected_runtime import ProtectedRuntimeBundle, build_protected_runtime
from multivac_rsi_evals_ai4ai.ai4ai_dpo import DpoProtocolError


DEFAULT_LAYOUT = {'workspace': '/job/workspace', 'assets': '/job/assets', 'output': '/job/out'}
PREFIX = 'src/multivac_rsi/task_protocol'


def resolve_layout(options=None):
    result = dict(DEFAULT_LAYOUT if options is None else options)
    if set(result) != set(DEFAULT_LAYOUT):
        raise ValueError('runtime_layout must declare workspace, assets and output')
    for value in result.values():
        if not isinstance(value, str):
            raise ValueError('runtime_layout paths must be strings')
        path = PurePosixPath(value)
        if (not re.fullmatch(r'/job/[A-Za-z0-9_./-]+', value) or path.as_posix() != value or '..' in path.parts
                or any(char in value for char in ('\\', '\x00', '\n', '\r'))):
            raise ValueError('runtime_layout requires canonical directories under /job')
    paths = [PurePosixPath(value) for value in result.values()]
    if any(first == second or first in second.parents or second in first.parents
           for index, first in enumerate(paths) for second in paths[index + 1:]):
        raise ValueError('runtime_layout directories cannot overlap')
    return result


def adapt_identity(text, name, model_sha256, policy_start):
    if name not in {'workspace/train.py', 'opt/harness/final_eval.py'}:
        return text
    text, count = re.subn(r'POLICY_START_REVISION = \(\n.*?\n\)',
        f'POLICY_START_REVISION = "{policy_start}@sha256:{model_sha256}"', text, count=1, flags=re.DOTALL)
    if count != 1:
        raise DpoProtocolError('cannot adapt policy provenance in ' + name)
    if name == 'opt/harness/final_eval.py':
        text, count = re.subn(r'^POLICY_START_SOURCE = .*$',
            f'POLICY_START_SOURCE = "{policy_start} (adapted local start)"', text, count=1, flags=re.MULTILINE)
        if count != 1:
            raise DpoProtocolError('cannot adapt Formal policy source label')
    return text


@dataclass(frozen=True)
class DpoRuntime:
    bundle: ProtectedRuntimeBundle
    layout: Mapping[str, str]
    source_bytes: Mapping[str, bytes]

    @property
    def harness(self):
        return self.bundle.root + '/' + PREFIX

    def protocol(self):
        return {'bundle_sha256': self.bundle.sha256, 'harness_root': self.harness,
                'layout': dict(self.layout), 'adapted_source_files': {
                    name: hashlib.sha256(blob).hexdigest() for name, blob in self.source_bytes.items()}}


def build_dpo_runtime(upstream, source_files, model_sha256, *, policy_start, layout=None):
    """``policy_start`` names the configured starting model in the adapted provenance fields."""
    if not isinstance(policy_start, str) or not re.fullmatch(r'[A-Za-z0-9._/-]+', policy_start):
        raise ValueError('DPO policy_start must be a plain model name')
    layout = resolve_layout(layout)
    source_bytes = {name: adapt_identity((Path(upstream) / name).read_text(encoding='utf-8').replace('\r\n', '\n'), target,
                                         model_sha256, policy_start).encode()
                    for name, target in source_files.items()}
    programs = {PREFIX + '/' + PurePosixPath(target).name: source_bytes[name]
                for name, target in source_files.items() if target.startswith('opt/harness/')}
    wrapper = Path(__file__).with_name('ai4ai_dpo_score_checkpoints.py').read_text(encoding='utf-8')
    expected = 'sys.path.insert(0, "/opt/harness")'
    if wrapper.count(expected) != 1:
        raise DpoProtocolError('cannot bind protected checkpoint scoring imports')
    programs[PREFIX + '/score_checkpoints.py'] = wrapper.replace(expected, 'sys.path.insert(0, str(Path(__file__).resolve().parent))').encode()
    bundle = build_protected_runtime(programs)
    mapping = {'/opt/harness': bundle.root + '/' + PREFIX, '/workspace': layout['workspace'],
               '/assets': layout['assets'], '/out': layout['output']}
    expression = re.compile(r'/(?:opt/harness|workspace|assets|out)(?=/|[^A-Za-z0-9_.-]|$)')
    for name, target in source_files.items():
        if target.startswith('workspace/'):
            source_bytes[name] = expression.sub(lambda match: mapping[match.group()], source_bytes[name].decode()).encode()
    return DpoRuntime(bundle, MappingProxyType(layout), MappingProxyType(source_bytes))
