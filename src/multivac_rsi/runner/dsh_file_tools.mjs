// RSI_DSH_FILE_TOOLS=shell_with_read: DSH keeps read and read_image; write and
// edit go through the shell. Selected by multivac_rsi.runner.engines._dsh_file_tools_patch.
//
// Under Landlock ABI 1 every cross-directory link or rename fails with EXDEV.
// DSH's write/edit publish from a sibling temp directory, so they are removed
// from every agent's tool list and denied if called anyway. read_image stores
// the image in the attachment store before the model sees it: it writes
// attachments/v1/tmp/<uuid> and hard-links it to attachments/v1/objects/<aa>/<sha256>.
// Each objects/<aa> shard is made a symlink to ../tmp, so that link stays in
// one directory and needs no cross-directory right. Nothing else changes: no
// permission, no path outside the store, no tool's own behaviour.
//
// DSH sets the store's home (<root>/../..) to mode 0700 when it first stores an
// image. If another uid owns that folder, that locks this process out of it:
// on a lease the profile is host-created and the boundary's root has no
// capabilities, so when the home was the profile the Agent lost its own
// sessions. engines.py gives the store its own home; read_image is refused if
// the home is not this process's.
//
// That depends on the store layout of the DSH runtime it was verified on. If
// the runtime or the layout is not that one, nothing is changed in the store
// and read_image is denied with a message saying why: it never half-works.
import {lstatSync, mkdirSync, readdirSync, readFileSync, readlinkSync, rmdirSync, statSync, symlinkSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {dirname, isAbsolute, join} from 'node:path';

export const name = 'multivac-rsi-file-tool-policy';
export const inject = ['tools', 'agents', 'attachments'];
export const WRITERS = ['write', 'edit'];
export const VERIFIED_RUNTIME = '0.1.5rc1';
export const PROBE = 'scripts/probe_dsh_read_image_boundary.py';
export const DENIAL = 'write and edit are unavailable in this deployment (RSI_DSH_FILE_TOOLS=shell_with_read): '
  + 'create and change files with the bash tool; read and read_image remain available';
const STAGING = '../tmp';
const SHARDS = Array.from({length: 256}, (_, index) => index.toString(16).padStart(2, '0'));

/** Why the store is not the layout this policy was verified on, or undefined when it is. Changes nothing. */
export function layoutProblem(store, runtimeVersion) {
  if (runtimeVersion !== VERIFIED_RUNTIME)
    return 'DSH runtime ' + JSON.stringify(runtimeVersion ?? null) + ' is not the verified ' + VERIFIED_RUNTIME;
  const root = store?.root;
  if (typeof root !== 'string' || !isAbsolute(root)) return 'the attachment store exposes no local root';
  if (typeof store.imageHostPath !== 'function') return 'the attachment store has no imageHostPath';
  const sha = 'ab' + '0'.repeat(62);
  let path;
  try { path = store.imageHostPath({attachmentId: 'sha256:' + sha}); } catch (error) {
    return 'the attachment store refused a sha256 reference: ' + String(error?.message ?? error).slice(0, 120);
  }
  if (path !== join(root, 'objects', 'ab', sha))
    return 'stored images are not at <root>/objects/<aa>/<sha256> (got ' + String(path).slice(0, 160) + ')';
  for (const shard of SHARDS) {
    const path = join(root, 'objects', shard);
    let info;
    try { info = lstatSync(path); } catch (error) { if (error.code === 'ENOENT') continue; throw error; }
    if (info.isSymbolicLink() && readlinkSync(path) === STAGING) continue;
    if (info.isDirectory() && !info.isSymbolicLink() && readdirSync(path).length === 0) continue;
    return 'objects/' + shard + ' already exists as ' + (info.isSymbolicLink() ? 'another link'
      : info.isDirectory() ? 'a folder holding objects' : 'a file');
  }
  return undefined;
}

/** Why DSH must not chmod the store home (<root>/../..), or undefined when this process owns it or will create it. */
export function storeHomeProblem(root, uid = process.getuid?.()) {
  const home = dirname(dirname(root));
  let info;
  try { info = statSync(home); } catch (error) { if (error.code === 'ENOENT') return undefined; throw error; }
  if (uid === undefined || info.uid === uid) return undefined;
  return 'the store home ' + home + ' belongs to uid ' + info.uid + ', not to this process (uid ' + uid
    + '), and DSH would set it to mode 0700, locking this process out of everything below it';
}

/** Make every objects/<aa> shard of a store that passed layoutProblem resolve to its staging directory. */
export function sameDirectoryAttachments(root) {
  mkdirSync(join(root, 'tmp'), {recursive: true, mode: 0o700});
  mkdirSync(join(root, 'objects'), {recursive: true, mode: 0o700});
  for (const shard of SHARDS) {
    const path = join(root, 'objects', shard);
    let info;
    try { info = lstatSync(path); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    if (info?.isSymbolicLink()) continue;
    if (info !== undefined) rmdirSync(path);  // empty: layoutProblem refused any other kind
    symlinkSync(STAGING, path);
  }
}

export function readImageRefusal(problem) {
  return 'read_image is unavailable: RSI_DSH_FILE_TOOLS=shell_with_read keeps it only on the DSH image store '
    + 'layout it was verified on, and here ' + problem + '. Nothing in the store was changed. Re-verify this '
    + 'DSH with ' + PROBE + ' and update multivac_rsi/runner/dsh_file_tools.mjs, or run a mode without images.';
}

export function apply(ctx, config) {
  if (config.mode !== 'shell_with_read'
      || createHash('sha256').update(readFileSync(new URL(import.meta.url))).digest('hex') !== config.module_sha256)
    throw new Error('Invalid multivac_rsi file tool policy module/configuration');
  let problem = layoutProblem(ctx.attachments, config.runtime_version);
  if (problem === undefined) {
    try { problem = storeHomeProblem(ctx.attachments.root); } catch (error) {
      problem = 'the store home could not be checked: ' + String(error?.message ?? error).slice(0, 160);
    }
  }
  if (problem === undefined) {
    try { sameDirectoryAttachments(ctx.attachments.root); } catch (error) {
      problem = 'preparing the store failed: ' + String(error?.message ?? error).slice(0, 160);
    }
  }
  const refusal = problem === undefined ? undefined : readImageRefusal(problem);
  if (refusal) ctx.logger?.warn?.('multivac_rsi file tool policy: ' + refusal);
  // A guard can only deny; it never grants what another guard refused.
  ctx.tools.guard(exec => WRITERS.includes(exec.name) ? DENIAL
    : exec.name === 'read_image' && refusal ? refusal : undefined);
  const scoped = new WeakSet();
  const restrict = agent => {
    if (scoped.has(agent)) return;
    scoped.add(agent);
    const present = WRITERS.filter(tool => ctx.tools.get(tool, agent) !== undefined);
    if (present.length) agent.ctx.tools.restrict({deny: present});
    // A restriction masks only inherited tools: a writer registered in the
    // agent's own scope stays in front of the model. Say so; the guard still denies it.
    const visible = WRITERS.filter(tool => (ctx.tools.schemas?.(agent) ?? []).some(schema => schema.name === tool));
    if (visible.length) ctx.logger?.warn?.('multivac_rsi file tool policy: ' + visible.join(', ')
      + ' registered in an agent scope stay visible to the model despite RSI_DSH_FILE_TOOLS=shell_with_read; '
      + 'the policy that registered them must withhold them (see dsh_tool_capabilities.mjs)');
  };
  ctx.on('agent/created', ({agent}) => restrict(agent));
  for (const agent of ctx.agents?.list?.() ?? []) restrict(agent);
}
