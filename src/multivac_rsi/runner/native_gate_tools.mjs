import net from 'node:net';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

const LIMIT = 16 << 20;
export const name = 'multivac-rsi-gate-tools';
export const inject = ['tools'];

function unixPath(endpoint) {
  const path = typeof endpoint === 'string' && endpoint.startsWith('unix://') ? endpoint.slice(7) : endpoint;
  if (typeof path !== 'string' || !path.startsWith('/') || path.startsWith('//') || path === '/'
      || path.split('/').includes('..') || /[\\\0\n\r]/.test(path))
    throw new Error('Native platform tools require the worker Unix relay');
  return path;
}

export function gateRequest(endpoint, request, signal, timeoutMs = 7200000) {
  let path;
  try { path = unixPath(endpoint); } catch (error) { return Promise.reject(error); }
  const payload = JSON.stringify(request) + '\n';
  if (Buffer.byteLength(payload) > LIMIT) return Promise.reject(new Error('Platform request exceeds size limit'));
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(new Error('Platform tool cancelled')); return; }
    const socket = net.createConnection({path});
    let chunks = [], bytes = 0, settled = false;
    function finish(error, value) {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', abort);
      socket.destroy();
      error ? reject(error) : resolve(value);
    }
    function abort() { finish(new Error('Platform tool cancelled')); }
    signal?.addEventListener('abort', abort, {once: true});
    socket.setTimeout(timeoutMs, () => finish(new Error('Platform tool observation timed out')));
    socket.on('error', () => finish(new Error('Worker platform relay unavailable')));
    socket.on('close', () => {
      if (!settled) finish(new Error('Worker platform relay closed without a complete response'));
    });
    socket.on('connect', () => socket.end(payload));
    socket.on('data', chunk => {
      bytes += chunk.length;
      if (bytes > LIMIT) { finish(new Error('Platform response exceeds size limit')); return; }
      chunks.push(chunk);
    });
    socket.on('end', () => {
      try {
        const value = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (!value || typeof value !== 'object' || Array.isArray(value) || typeof value.ok !== 'boolean')
          throw new Error('invalid');
        finish(null, value);
      } catch { finish(new Error('Invalid platform relay response')); }
    });
  });
}

export function apply(ctx, config) {
  if (createHash('sha256').update(readFileSync(new URL(import.meta.url))).digest('hex') !== config.module_sha256)
    throw new Error('Native platform tool module differs from its configuration');
  const endpoint = process.env.RSI_AGENT_GATE;
  unixPath(endpoint);
  for (const operation of config.operations) {
    ctx.tools.register({
      name: operation.name,
      description: operation.description,
      parameters: operation.parameters,
      output: {schema: {type: 'object', additionalProperties: true},
        render: (_args, value) => [{type: 'text', text: JSON.stringify(value)}]},
      async execute(args, exec) {
        if (!args || typeof args !== 'object' || Array.isArray(args) || 'op' in args || 'gate_token' in args)
          throw new Error('Invalid platform tool arguments');
        for (const key of operation.parameters.required ?? []) {
          if (!(key in args)) throw new Error('Missing required platform tool argument: '+key);
        }
        for (const [key, schema] of Object.entries(operation.parameters.properties ?? {})) {
          if (!(key in args)) continue;
          const value = args[key];
          if (schema.type === 'string' && (typeof value !== 'string' || !value.trim()))
            throw new Error('Invalid platform string argument: '+key);
          if (schema.type === 'boolean' && typeof value !== 'boolean')
            throw new Error('Invalid platform boolean argument: '+key);
          if (schema.type === 'number' && (typeof value !== 'number' || !Number.isFinite(value)
              || value < (schema.minimum ?? -Infinity) || value > (schema.maximum ?? Infinity)))
            throw new Error('Invalid platform numeric argument: '+key);
          if (schema.type === 'object' && (!value || typeof value !== 'object' || Array.isArray(value)))
            throw new Error('Invalid platform object argument: '+key);
        }
        const value = await gateRequest(endpoint, {...args, op: operation.op}, exec.signal);
        // Layer messages count as delivered only on this acknowledgement.
        const ids = value?.result?.layer_message_ids ?? value?.layer_message_ids;
        if (Array.isArray(ids) && ids.length)
          await gateRequest(endpoint, {op: 'layer.ack', ids}, undefined, 15000).catch(() => null);
        return value;
      },
    });
  }
}
