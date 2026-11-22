import json
import pytest
from pathlib import Path
from multivac_rsi.runner.engines import _dsh_file_tools_patch


def test_shell_composition_disables_native_file_plugin_without_changing_permission_policy(tmp_path):
    path = _dsh_file_tools_patch(tmp_path, 'shell')
    assert json.loads(path.read_text()) == [{'id': 'tool-fs', 'disabled': True}]
    assert _dsh_file_tools_patch(tmp_path, 'shell') == path
    assert _dsh_file_tools_patch(tmp_path, 'native') is None


def test_unknown_or_modified_tool_composition_fails_closed(tmp_path):
    with pytest.raises(ValueError):
        _dsh_file_tools_patch(tmp_path, 'other')
    path = _dsh_file_tools_patch(tmp_path, 'shell')
    path.write_text('[{"id":"sandbox-policy","disabled":true}]')
    with pytest.raises(ValueError, match='changed'):
        _dsh_file_tools_patch(tmp_path, 'shell')


def test_configured_shell_composition_reaches_sdk(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace, ModuleType
    from pathlib import Path
    from multivac_rsi.runner.engines import DshHarness
    observed = {}
    class SDK:
        def __init__(self, **options): observed.update(options)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response='done', finish_reason='stop', events=[])
    module = ModuleType('deepseek_harness')
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, 'deepseek_harness', module)
    monkeypatch.setenv('RSI_DSH_FILE_TOOLS', 'shell')
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        assert harness.run_turn('task', session_id='test').status == 'ok'
        patches = [json.loads(Path(path).read_text()) for path in observed['patches']]
        assert [{'id': 'tool-fs', 'disabled': True}] in patches
    finally:
        harness.stop()


def test_web_tools_can_be_removed_for_a_driver_only_session(tmp_path, monkeypatch):
    from multivac_rsi.runner.engines import _dsh_web_tools_patch
    assert _dsh_web_tools_patch(tmp_path, 'native') is None
    path = _dsh_web_tools_patch(tmp_path, 'disabled')
    assert json.loads(path.read_text()) == [{'id': 'tool-web', 'disabled': True}]
    with pytest.raises(ValueError):
        _dsh_web_tools_patch(tmp_path, 'off')


# -- shell_with_read: read and read_image kept, writes through the shell ----------------

MODULE = Path(__file__).parents[1] / 'src/multivac_rsi/runner/dsh_file_tools.mjs'


def test_shell_with_read_inserts_the_checksummed_policy_instead_of_removing_tool_fs(tmp_path, monkeypatch):
    import hashlib
    import multivac_rsi.runner.engines as engines
    monkeypatch.setattr(engines, '_dsh_runtime_version', lambda: '0.1.5rc1')
    path = _dsh_file_tools_patch(tmp_path, 'shell_with_read')
    store, policy = json.loads(path.read_text())
    (row,) = policy['insert']
    # The attachment store gets its own home below the profile (see the next test).
    assert store == {'id': 'attachment-local', 'config': {'dshHome': str(tmp_path / 'multivac-rsi-attachments')}}
    assert row['id'] == 'multivac-rsi-file-tool-policy' and Path(row['name']) == MODULE.resolve()
    assert row['config'] == {'mode': 'shell_with_read', 'runtime_version': '0.1.5rc1',
                             'module_sha256': hashlib.sha256(MODULE.read_bytes()).hexdigest()}
    assert {'id': 'tool-fs', 'disabled': True} not in json.loads(path.read_text())
    assert _dsh_file_tools_patch(tmp_path, 'shell_with_read') == path
    path.write_text('[]')
    with pytest.raises(ValueError, match='changed'):
        _dsh_file_tools_patch(tmp_path, 'shell_with_read')


def test_shell_with_read_keeps_the_store_from_locking_the_host_created_profile(tmp_path):
    """aisle-pka-smoke-20261117b: the store home was the profile, which the host
    creates; DSH set it to 0700 on the first read_image, and the capability-less
    root Agent lost its own session file (EACCES) and its trace export."""
    path = _dsh_file_tools_patch(tmp_path / 'profile', 'shell_with_read')
    (store,) = [row for row in json.loads(path.read_text()) if row.get('id') == 'attachment-local']
    home = Path(store['config']['dshHome'])
    assert home.parent == tmp_path / 'profile' and home.is_absolute()
    assert not home.exists()   # created by the session's own process, never by the host
    for other in ('shell', 'native'):
        patch = _dsh_file_tools_patch(tmp_path / other, other)
        assert patch is None or 'attachment-local' not in patch.read_text()


def test_which_configuration_removes_the_dsh_image_tool():
    from multivac_rsi.runner.engines import DshHarness
    assert DshHarness.image_tool_removed_by({}) is None
    assert DshHarness.image_tool_removed_by({'RSI_DSH_FILE_TOOLS': 'native'}) is None
    assert DshHarness.image_tool_removed_by({'RSI_DSH_FILE_TOOLS': 'shell_with_read'}) is None
    assert 'RSI_DSH_FILE_TOOLS=shell removes' in DshHarness.image_tool_removed_by({'RSI_DSH_FILE_TOOLS': 'shell'})
    assert 'is not one of' in DshHarness.image_tool_removed_by({'RSI_DSH_FILE_TOOLS': 'other'})
    from multivac_rsi.harness_engine import harness_engines
    engines = harness_engines()
    assert engines['dsh'].configured_modalities({'RSI_DSH_FILE_TOOLS': 'shell'})[0] == ('text',)
    assert engines['dsh'].configured_modalities({'RSI_DSH_FILE_TOOLS': 'shell_with_read'}) == (('text', 'image'), '')
    # Another engine ignores DSH's option.
    assert engines['pi'].configured_modalities({'RSI_DSH_FILE_TOOLS': 'shell'}) == (('text', 'image'), '')


def _node():
    import shutil
    node = shutil.which('node')
    if not node:
        pytest.skip('Node runtime unavailable')
    return node


def _run_node(script, config):
    import subprocess
    script = script.replace('MODULE', json.dumps(MODULE.resolve().as_uri())).replace('CONFIG', json.dumps(config))
    result = subprocess.run([_node(), '--input-type=module', '-e', script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _config(runtime='0.1.5rc1'):
    import hashlib
    return {'mode': 'shell_with_read', 'runtime_version': runtime,
            'module_sha256': hashlib.sha256(MODULE.read_bytes()).hexdigest()}


#: A fake DSH 0.1.5rc1 store in the node scripts: objects at <root>/objects/<aa>/<sha256>.
POLICY = """
import {apply, DENIAL} from MODULE;
import {join} from 'node:path';
const guards=[], hooks={}, restricted=[], warnings=[];
const known=new Set(['read','read_image','write','edit','bash']);
const store={root:ROOT, imageHostPath:ref=>{const sha=/^sha256:([a-f0-9]{64})$/.exec(ref.attachmentId)[1];
  return LAYOUT;}};
const ctx={attachments:store,tools:{guard:g=>guards.push(g),get:(n,a)=>known.has(n)?{name:n}:undefined},
  on:(n,f)=>hooks[n]=f, agents:{list:()=>[]}, logger:{warn:m=>warnings.push(m)}};
apply(ctx,CONFIG);
const agent={ctx:{tools:{restrict:f=>restricted.push(f)}}};
hooks['agent/created']({agent}); hooks['agent/created']({agent});
const verdict=name=>guards[0]({name,arguments:{}})??null;
let tampered=false; try{apply(ctx,{...CONFIG,module_sha256:'0'})}catch{tampered=true}
let otherMode=false; try{apply(ctx,{...CONFIG,mode:'shell'})}catch{otherMode=true}
console.log(JSON.stringify({restricted, write:verdict('write'), edit:verdict('edit'), read:verdict('read'),
  read_image:verdict('read_image'), bash:verdict('bash'), denial:DENIAL, tampered, otherMode, warnings}));
"""
VERIFIED_LAYOUT = "join(ROOT_JS,'objects',sha.slice(0,2),sha)"


def _policy(root, config, layout=VERIFIED_LAYOUT):
    script = POLICY.replace('LAYOUT', layout.replace('ROOT_JS', json.dumps(str(root)))).replace(
        'ROOT', json.dumps(str(root)))
    return _run_node(script, config)


def test_node_policy_hides_and_denies_writes_and_keeps_reads(tmp_path):
    import os
    root = tmp_path / 'attachments/v1'
    seen = _policy(root, _config())
    assert seen['restricted'] == [{'deny': ['write', 'edit']}]
    assert seen['write'] == seen['edit'] == seen['denial'] and 'bash tool' in seen['denial']
    assert seen['read'] is None and seen['read_image'] is None and seen['bash'] is None
    assert seen['tampered'] and seen['otherMode'] and not seen['warnings']
    shards = list((root / 'objects').iterdir())
    assert len(shards) == 256 and all(os.readlink(s) == '../tmp' for s in shards)


@pytest.mark.parametrize('case, runtime, prepare, layout, reason', [
    ('another runtime', '0.2.0', None, VERIFIED_LAYOUT, 'DSH runtime "0.2.0" is not the verified 0.1.5rc1'),
    ('runtime unknown', None, None, VERIFIED_LAYOUT, 'DSH runtime null is not the verified'),
    ('another path shape', '0.1.5rc1', None, "join(ROOT_JS,'images',sha)", 'stored images are not at'),
    ('a shard holding objects', '0.1.5rc1', 'folder', VERIFIED_LAYOUT, 'objects/7f already exists as a folder holding objects'),
    ('a shard linked elsewhere', '0.1.5rc1', 'link', VERIFIED_LAYOUT, 'objects/7f already exists as another link'),
])
def test_node_policy_denies_read_image_loudly_and_changes_nothing_on_an_unverified_store(
        tmp_path, case, runtime, prepare, layout, reason):
    root = tmp_path / 'attachments/v1'
    if prepare:
        (root / 'objects').mkdir(parents=True)
        if prepare == 'folder':
            (root / 'objects/7f').mkdir()
            (root / 'objects/7f/old').write_text('kept')
        else:
            (root / 'objects/7f').symlink_to('/elsewhere')
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*'))
    seen = _policy(root, _config(runtime), layout)
    refusal = seen['read_image']
    assert refusal and reason in refusal and 'scripts/probe_dsh_read_image_boundary.py' in refusal, case
    assert 'Nothing in the store was changed' in refusal and seen['warnings']
    # No half-working store: nothing was created or replaced.
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')) == before
    # The write side does not depend on the store.
    assert seen['write'] == seen['denial'] and seen['restricted'] == [{'deny': ['write', 'edit']}]
    assert seen['read'] is None


@pytest.mark.skipif(__import__('os').getuid() == 0, reason='needs a store home owned by another uid')
def test_node_policy_refuses_read_image_when_another_uid_owns_the_store_home(tmp_path):
    """DSH would chmod that home 0700 and lock this process out of it."""
    import os
    # A root at /attachments/v1 has the root-owned '/' as its home.
    seen = _policy('/attachments/v1', _config())
    refusal = seen['read_image']
    assert refusal and 'the store home / belongs to uid 0, not to this process (uid %d)' % os.getuid() in refusal
    assert 'mode 0700' in refusal and seen['warnings'] and not os.path.exists('/attachments')
    assert seen['read'] is None and seen['write'] == seen['denial']


def test_node_policy_accepts_a_store_home_it_owns_or_creates(tmp_path):
    for root in (tmp_path / 'owned/attachments/v1', tmp_path / 'absent/home/attachments/v1'):
        if 'owned' in str(root):
            (tmp_path / 'owned').mkdir()
        assert _policy(root, _config())['read_image'] is None
        assert (root / 'objects/ab').is_symlink()


def test_node_attachment_shards_publish_within_one_directory(tmp_path):
    """The property Landlock ABI 1 needs: staging file and object path share one parent directory."""
    import os
    root = tmp_path / 'attachments/v1'
    (root / 'objects/00').mkdir(parents=True)   # an empty shard (a native session's leftover) becomes a link
    seen = _policy(root, _config())
    assert seen['read_image'] is None
    for shard in (root / 'objects').iterdir():
        assert shard.is_symlink() and os.readlink(shard) == '../tmp'
        assert os.path.realpath(shard) == os.path.realpath(root / 'tmp')
    # What DSH's store does: stage in tmp, hard-link to objects/<aa>/<sha256>.
    staged = root / 'tmp/0123-staged'
    staged.write_bytes(b'image')
    os.link(staged, root / 'objects/ab/abcdef')
    assert (root / 'objects/ab/abcdef').read_bytes() == b'image'
    assert os.path.dirname(os.path.realpath(root / 'objects/ab/abcdef')) == os.path.realpath(staged.parent)
    # Applying again (a second session on the same profile) keeps it as it is.
    assert _policy(root, _config())['read_image'] is None


def test_the_session_worker_will_not_start_an_image_session_without_the_image_tool(tmp_path, monkeypatch):
    from multivac_rsi_evals_harness_support import dsh_harness_worker
    harness = tmp_path / 'harness'
    (harness / 'skills').mkdir(parents=True)
    (harness / 'AGENTS.md').write_text('x')
    (tmp_path / 'B0.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    (tmp_path / 'questions.json').write_text(json.dumps([{'id': 'q1', 'prompt': '?', 'files': [
        {'from': str(tmp_path / 'B0.png'), 'to': 'spectra/B0.png'}]}]))
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'harness': str(harness), 'questions': str(tmp_path / 'questions.json'),
                                  'workroot': str(tmp_path / 'sessions'), 'driver': {'kind': 'local_serve'}}))
    monkeypatch.setenv('RSI_DSH_FILE_TOOLS', 'shell')
    with pytest.raises(SystemExit, match='spectra/B0.png.*RSI_DSH_FILE_TOOLS=shell removes'):
        dsh_harness_worker._session(config, 0)
    assert not (tmp_path / 'sessions/q0000/spectra/B0.png').exists()


def test_a_failed_native_export_records_the_os_error_without_its_path():
    from multivac_rsi.runner.main import _os_error_text
    error = PermissionError(13, 'Permission denied', '/workspace/secret/session.v3.jsonl.zstd')
    assert _os_error_text(error) == 'EACCES: Permission denied while exporting the native session'
    assert _os_error_text(ValueError('x')) is None and _os_error_text(OSError('no errno')) is None


# -- shell_with_read beside the standing tool policy (RSI_DSH_ESCALATION_FIELDS=disabled) ---------
#
# aisle-pka-smoke-20261117c: the Agent's requests listed 23 tools, write and edit
# among them. The standing policy re-registers each tool with escalation fields
# (bash, write, edit) in the agent's own scope, and DSH keeps a scoped
# registration visible through any tools.restrict mask ("masks intersect, scoped
# registrations stay visible"). The fake runtime below has exactly those semantics.

STANDING = Path(__file__).parents[1] / 'src/multivac_rsi/runner/dsh_tool_capabilities.mjs'

TWO_POLICIES = """
import * as files from FILES;
import * as standing from STANDING;
import {join} from 'node:path';
const escalating = new Set(['bash', 'write', 'edit']);
const globals = new Map();
for (const name of ['bash', 'edit', 'glob', 'read', 'read_image', 'write']) {
  const properties = {file_path: {type: 'string'}};
  if (escalating.has(name)) Object.assign(properties, {sandbox_permissions: {type: 'string'}, justification: {type: 'string'}});
  globals.set(name, {name, description: name, parameters: {type: 'object', properties}, execute: async () => name});
}
const inherited = (agent, name) => agent.masks.every(mask =>
  mask.deny ? !mask.deny.includes(name) : mask.allow ? mask.allow.includes(name) : true);
const visible = agent => {
  const out = new Map();
  for (const [name, tool] of globals) if (!agent || inherited(agent, name)) out.set(name, tool);
  if (agent) for (const [name, tool] of agent.scoped) out.set(name, tool);   // scoped stays visible
  return out;
};
const hooks = [], guards = [], warnings = [];
const store = {root: ROOT, imageHostPath: ref => {
  const sha = /^sha256:([a-f0-9]{64})$/.exec(ref.attachmentId)[1]; return join(ROOT, 'objects', sha.slice(0, 2), sha);}};
const ctx = {attachments: store, logger: {warn: m => warnings.push(m)}, agents: {list: () => []},
  on: (event, handler) => event === 'agent/created' && hooks.push(handler),
  tools: {guard: g => guards.push(g), get: (name, agent) => visible(agent).get(name),
          schemas: agent => [...visible(agent).values()].map(({execute, ...schema}) => schema)}};
const policies = {files: [files, FILES_CONFIG], standing: [standing, STANDING_CONFIG]};
for (const which of ORDER) policies[which][0].apply(ctx, policies[which][1]);
const agent = {scoped: new Map(), masks: []};
agent.ctx = {tools: {restrict: mask => { agent.masks.push(mask); return () => {}; },
                     register: tool => { agent.scoped.set(tool.name, tool); return () => {}; }}};
for (const handler of hooks) handler({agent});
const offered = [...visible(agent).keys()].sort();
const denied = name => guards.map(g => g({name, arguments: {}})).find(v => v !== undefined) ?? null;
console.log(JSON.stringify({offered, warnings, write: denied('write'), edit: denied('edit'),
  bash_projected: agent.scoped.get('bash')?.description.includes('Deployment interface') ?? false}));
"""


def _two_policies(tmp_path, order, withheld):
    import hashlib
    from multivac_rsi.runner.dsh_tool_capabilities import standing_tool_patch
    standing = json.loads(standing_tool_patch(tmp_path / 'profile', 'disabled', withheld=withheld).read_text())
    script = (TWO_POLICIES.replace('FILES_CONFIG', json.dumps(_config()))
              .replace('STANDING_CONFIG', json.dumps(standing[0]['insert'][0]['config']))
              .replace('FILES', json.dumps(MODULE.resolve().as_uri()))
              .replace('STANDING', json.dumps(STANDING.resolve().as_uri()))
              .replace('ORDER', json.dumps(order))
              .replace('ROOT', json.dumps(str(tmp_path / 'home/attachments/v1'))))
    return _run_node(script, {})


@pytest.mark.parametrize('order', [['files', 'standing'], ['standing', 'files']])
def test_node_write_and_edit_are_never_offered_beside_the_standing_policy(tmp_path, order):
    from multivac_rsi.runner.engines import dsh_withheld_tools
    seen = _two_policies(tmp_path, order, dsh_withheld_tools('shell_with_read'))
    assert seen['offered'] == ['bash', 'glob', 'read', 'read_image']
    assert seen['write'] and seen['edit'] and 'bash tool' in seen['write']
    assert seen['bash_projected'] and not seen['warnings']


def test_node_without_withholding_the_standing_policy_puts_writers_back_and_says_so(tmp_path):
    """The 20261117c failure, reproduced: the standing policy's handler first."""
    seen = _two_policies(tmp_path, ['standing', 'files'], ())
    assert seen['offered'] == ['bash', 'edit', 'glob', 'read', 'read_image', 'write']
    assert seen['write'] and seen['edit']                       # the guard still denies them
    assert any('edit, write' in w or 'write, edit' in w for w in seen['warnings'])


def test_the_agents_patch_set_withholds_writers_from_the_standing_policy(tmp_path, monkeypatch):
    """The Agent's real profile setup: shell_with_read plus RSI_DSH_ESCALATION_FIELDS=disabled."""
    import sys
    from types import SimpleNamespace, ModuleType
    from multivac_rsi.runner.engines import DshHarness
    observed = {}

    class SDK:
        def __init__(self, **options): observed.update(options)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response='done', finish_reason='stop', events=[])
    module = ModuleType('deepseek_harness')
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, 'deepseek_harness', module)
    for mode, withheld in (('shell_with_read', ['edit', 'write']), ('shell', None), ('native', None)):
        observed.clear()
        monkeypatch.setenv('RSI_DSH_FILE_TOOLS', mode)
        monkeypatch.setenv('RSI_DSH_ESCALATION_FIELDS', 'disabled')
        harness = DshHarness()
        harness.start(workdir=tmp_path / mode, config={})
        try:
            assert harness.run_turn('task', session_id='test').status == 'ok'
            rows = [row for path in observed['patches'] for entry in json.loads(Path(path).read_text())
                    for row in entry.get('insert', ())]
            (standing,) = [row for row in rows if row['id'] == 'multivac-rsi-standing-tool-policy']
            assert standing['config'].get('withheld') == withheld, mode
        finally:
            harness.stop()
