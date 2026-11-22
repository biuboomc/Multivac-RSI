// SPDX-License-Identifier: MIT
// Resume-only SDK transport using DSH's public Agent and persistence services.
// SDK message/event shapes follow DeepSeek Harness (MIT), 0.1.5rc1.
import {createInterface} from 'node:readline';
import {randomUUID} from 'node:crypto';
import {realpath, writeFile} from 'node:fs/promises';

export const name = 'multivac-rsi-dsh-restore-server';
export const inject = ['agents', 'sessionPersistence', 'loader'];

function freeze(value) {
  if (value && typeof value === 'object') {
    for (const item of Object.values(value)) freeze(item);
    Object.freeze(value);
  }
  return value;
}

export function apply(ctx, config) {
  if (typeof config.sessionId !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(config.sessionId)
      || !Number.isSafeInteger(config.minimumSeq) || config.minimumSeq < 1
      || typeof config.cwd !== 'string' || typeof config.receiptPath !== 'string') {
    throw new Error('invalid native restoration binding');
  }
  const send = value => process.stdout.write(JSON.stringify(value) + '\n');
  const notify = (method, params) => send({jsonrpc:'2.0', method, params});
  let selection, handle, restoring, shutdownTask;
  let shuttingDown = false;
  const listeners = [
    ctx.on('session/event', (session, event) => {
      if (String(session.id) === config.sessionId) notify('session.event', {sessionId:config.sessionId, event});
    }),
    ctx.on('agent/status', ({agent, status}) => {
      if (String(agent.session.id) === config.sessionId) notify('session.status', {sessionId:config.sessionId, status});
    }),
  ];
  async function restore() {
    if (handle) return handle;
    if (shuttingDown) throw new Error('native restore server is shutting down');
    restoring ??= (async () => {
      if (ctx.agents.get(config.sessionId) || ctx.get('sessions')?.get(config.sessionId)) {
        throw new Error('native session is already active');
      }
      const saved = await ctx.sessionPersistence.stat(config.sessionId);
      const header = saved?.header;
      if (!header || header.parentSession !== undefined || header.origin === 'subagent') {
        throw new Error('native root session is missing or not resumable');
      }
      if (await realpath(header.cwd) !== await realpath(config.cwd)) {
        throw new Error('persisted native working directory differs');
      }
      const restored = await ctx.agents.resume({resumeSessionId:config.sessionId, agentOptions:selection});
      try {
        const session = restored.agent.session;
        if (String(session.id) !== config.sessionId || session.seq < config.minimumSeq
            || await realpath(session.header.cwd) !== await realpath(config.cwd)) {
          throw new Error('restored native history or working directory differs');
        }
        await writeFile(config.receiptPath, JSON.stringify({
          schema_version:'multivac_rsi.dsh_native_restore.v1', session_id:config.sessionId,
          restored_seq:session.seq, minimum_seq:config.minimumSeq,
          operation:'agents.resume', created_new_session:false,
        })+'\n', {flag:'wx', mode:0o600});
        handle = restored;
        return handle;
      } catch (error) {
        await restored.dispose();
        throw error;
      }
    })();
    return restoring;
  }
  async function dispatch(method, params) {
    if (method === 'initialize') {
      if (selection) throw new Error('restore server is already initialized');
      await ctx.get('loader')?.await();
      if (await realpath(params.cwd) !== await realpath(config.cwd)) throw new Error('configured workspace differs');
      if (typeof params.provider !== 'string' || !params.provider || typeof params.model !== 'string' || !params.model
          || !Number.isSafeInteger(params.maxTokens) || params.maxTokens < 1) throw new Error('invalid restored model selection');
      selection = {provider:params.provider, model:params.model, maxTokens:params.maxTokens,
        ...(params.reasoningEffort === undefined ? {} : {reasoningEffort:params.reasoningEffort})};
      await ctx.get('llm').resolveCallConfig(selection);
      return {serverInfo:{name, version:'1'}};
    }
    if (method === 'session/prompt') {
      if (!selection || params.sessionId !== config.sessionId) throw new Error('unbound native restore request');
      if (!Array.isArray(params.contentBlocks) || !params.contentBlocks.length
          || params.contentBlocks.some(block => block.type !== 'text' || typeof block.text !== 'string')) {
        throw new Error('native restore transport currently supports text prompts only');
      }
      const record = await restore();
      if (ctx.agents.get(record.agent.id) !== record.agent) throw new Error('restored agent is no longer active');
      const message = freeze({id:randomUUID(), role:'user', content:params.contentBlocks, source:{kind:'user'}});
      record.agent.followup(message);
      return {messageId:message.id};
    }
    if (method === 'shutdown') {
      shuttingDown = true;
      shutdownTask ??= (async () => {
        if (restoring) await restoring.catch(() => {});
        if (handle) await handle.dispose();
        for (const off of listeners) off();
        return {};
      })();
      return shutdownTask;
    }
    throw new Error('unsupported native restore method');
  }
  const input = createInterface({input:process.stdin, crlfDelay:Infinity});
  input.on('line', line => {
    let request;
    try { request = JSON.parse(line); } catch { return; }
    if (request.jsonrpc !== '2.0' || request.id === undefined || typeof request.method !== 'string') return;
    void dispatch(request.method, request.params ?? {}).then(result => {
      send({jsonrpc:'2.0', id:request.id, result});
      if (request.method === 'shutdown') setImmediate(() => {
        void ctx.root.fiber.dispose().then(() => process.exit(0), () => process.exit(1));
      });
    }, error => send({jsonrpc:'2.0', id:request.id, error:{code:-32000, message:String(error.message)}}));
  });
  ctx.effect(() => () => input.close());
}
