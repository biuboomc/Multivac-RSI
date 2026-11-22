import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

export const name = 'multivac-rsi-standing-tool-policy';
export const inject = ['tools', 'agents'];
const forbidden = ['sandbox_permissions', 'justification'];
function hasEscalation(args) {
  return args && typeof args === 'object' && forbidden.some(key => key in args);
}

export function apply(ctx, config) {
  if (config.mode !== 'disabled' || createHash('sha256').update(readFileSync(new URL(import.meta.url))).digest('hex') !== config.module_sha256)
    throw new Error('Invalid standing tool policy module/configuration');
  const withheld = config.withheld ?? [];
  if (!Array.isArray(withheld) || withheld.some(name => typeof name !== 'string'))
    throw new Error('Invalid standing tool policy module/configuration');
  const names = new Set();
  const scoped = new WeakSet();
  // A guard can only deny. It never grants an operation another guard refused.
  ctx.tools.guard(exec => names.has(exec.name) && hasEscalation(exec.arguments)
    ? 'Per-call sandbox escalation arguments are disabled by this deployment' : undefined);
  ctx.on('agent/created', ({agent}) => {
    if (scoped.has(agent)) return;
    scoped.add(agent);
    for (const schema of ctx.tools.schemas(agent)) {
      if (!schema.parameters?.properties || !('sandbox_permissions' in schema.parameters.properties)) continue;
      // Withheld by another policy (shell_with_read: write, edit). A scoped
      // registration stays visible through tools.restrict, so re-registering
      // one would put it back in front of the model.
      if (withheld.includes(schema.name)) continue;
      const original = ctx.tools.get(schema.name, agent);
      if (!original || typeof original.execute !== 'function') throw new Error('Native tool definition unavailable');
      names.add(schema.name);
      const parameters = structuredClone(original.parameters);
      for (const key of forbidden) delete parameters.properties[key];
      if (parameters.required) parameters.required = parameters.required.filter(key => !forbidden.includes(key));
      agent.ctx.tools.register({...original, parameters,
        description: original.description + '\nDeployment interface: per-call sandbox escalation fields are disabled. Use ordinary arguments under the configured standing policy; inaccessible paths remain inaccessible.',
        async execute(args, exec) {
          if (hasEscalation(args)) throw new Error('Per-call sandbox escalation arguments are disabled by this deployment');
          // Original identity, cancellation, executor, output and OS policy survive.
          return original.execute(args, exec);
        }});
    }
  });
}
