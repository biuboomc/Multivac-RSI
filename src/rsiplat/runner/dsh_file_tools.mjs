// RSI_DSH_FILE_TOOLS=shell_with_read: DSH keeps read and read_image; write and
// edit go through the shell. Selected by rsiplat.runner.engines._dsh_file_tools_patch.
//
// Under Landlock ABI 1 every cross-directory link or rename fails with EXDEV.
// DSH's write/edit publish from a sibling temp directory, so they are removed
// from every agent's tool list and denied if called anyway. read_image stores
// the image in the attachment store before the model sees it: it writes
// attachments/v1/tmp/<uuid> and hard-links it to attachments/v1/objects/<aa>/<sha256>.
// Each objects/<aa> shard is made a symlink to ../tmp, so that link stays in
// one directory and needs no cross-directory right. Nothing else changes: no
// permission, no path outside the store, no tool's own behaviour.
import {lstatSync, mkdirSync, readdirSync, readFileSync, readlinkSync, rmdirSync, symlinkSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {isAbsolute, join} from 'node:path';

export const name = 'rsiplat-file-tool-policy';
export const inject = ['tools', 'agents', 'attachments'];
export const WRITERS = ['write', 'edit'];
export const DENIAL = 'write and edit are unavailable in this deployment (RSI_DSH_FILE_TOOLS=shell_with_read): '
  + 'create and change files with the bash tool; read and read_image remain available';
const STAGING = '../tmp';

/** Make every objects/<aa> shard of the attachment store `root` resolve to its staging directory.
 *  Returns the shards left as they were: real directories that already hold objects. */
export function sameDirectoryAttachments(root) {
  if (typeof root !== 'string' || !isAbsolute(root))
    throw new Error('rsiplat file tool policy: the attachment store exposes no local root, so read_image cannot be kept');
  mkdirSync(join(root, 'tmp'), {recursive: true, mode: 0o700});
  const objects = join(root, 'objects');
  mkdirSync(objects, {recursive: true, mode: 0o700});
  const kept = [];
  for (let index = 0; index < 256; index += 1) {
    const shard = join(objects, index.toString(16).padStart(2, '0'));
    let info;
    try { info = lstatSync(shard); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    if (info === undefined) { symlinkSync(STAGING, shard); continue; }
    if (info.isSymbolicLink() && readlinkSync(shard) === STAGING) continue;
    if (info.isDirectory() && readdirSync(shard).length === 0) { rmdirSync(shard); symlinkSync(STAGING, shard); continue; }
    kept.push(shard);
  }
  return kept;
}

export function apply(ctx, config) {
  if (config.mode !== 'shell_with_read'
      || createHash('sha256').update(readFileSync(new URL(import.meta.url))).digest('hex') !== config.module_sha256)
    throw new Error('Invalid rsiplat file tool policy module/configuration');
  const kept = sameDirectoryAttachments(ctx.attachments?.root);
  if (kept.length) ctx.logger?.warn?.('rsiplat file tool policy: ' + kept.length + ' attachment shards already hold objects and stay directories');
  // A guard can only deny; it never grants what another guard refused.
  ctx.tools.guard(exec => WRITERS.includes(exec.name) ? DENIAL : undefined);
  const scoped = new WeakSet();
  const restrict = agent => {
    if (scoped.has(agent)) return;
    scoped.add(agent);
    const present = WRITERS.filter(tool => ctx.tools.get(tool, agent) !== undefined);
    if (present.length) agent.ctx.tools.restrict({deny: present});
  };
  ctx.on('agent/created', ({agent}) => restrict(agent));
  for (const agent of ctx.agents?.list?.() ?? []) restrict(agent);
}
