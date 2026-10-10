# Configured DSH tool escalation interface

The real gpt-6-luna source run repeatedly supplied sandbox_permissions equal to
the standing danger-full-access mode. The SDK rejected those requests before IO.
Prompt-only omission guidance was insufficient. No permission failure or scoring
attempt should be converted into success.

Inspected SDK source is dsh-v0.1.5-rc.1, commit
183f08e9c6dde7e36cd2318eaee70b0da08fb35e.
Public seams found: ToolRuntime.get/schemas/register, agent.ctx scoped tool
shadowing, ToolRuntime.guard (monotonic denial), and agent/created with {agent}.
The tools scoped.spec.ts test proves a scoped tool can shadow a global tool with
one advertised schema. Execution guards cannot grant permission and scope-based
runtime policy is resolved using the original execution's agent/session.

Next implementation:

1. Add an optional frozen DSH adapter configuration selecting native or disabled
   per-call escalation fields. Native remains the compatible default. Unknown
   modes and changed patch/module bytes fail closed. This is a Harness interface
   configuration, not a task-specific Kernel branch or an OS policy relaxation.
2. In disabled mode, install a digest-bound SDK extension after core tool plugins.
   On agent creation, shadow native tool definitions advertising sandbox_permissions
   with schemas omitting that field and paired justification. Delegate legitimate
   calls to the original execute/output callbacks, carrying the original identity
   and cancellation signal. Do not silently strip an escalation request and run it.
3. Reject explicit forbidden fields through a monotonic execution guard and wrapper
   validation. Preserve original sandbox/approval denial semantics and never change
   permission presets, mounts, filesystem scopes, network policies or credentials.
   Do not remove unrelated domain justification fields from arbitrary user tools.
4. Verify API signatures and effect ownership against the actual installed SDK,
   not only source mocks. Use a no-provider scripted SDK probe to inspect advertised
   schemas, execute real allowed IO, refuse forged fields, and retain actual OS
   denial where configured. Unit schema/guard tests are preparatory evidence only.
5. Start a fresh real Agent source task with this explicit option; audit native
   requests, source versions, Compute executions/outputs, feedback and final choice.
   Retain prior failed runs and limits. Do not insert Host research candidates or
   lower attempt minima. Use the already authorized credential with non-echoing
   stdin; no duplicate authorization question is needed.

Dev-open still cannot demonstrate private-data/management-credential isolation.
This adaptation must not be represented as fulfilling that separate full-goal
requirement. AAR successor recovery also needs explicit predecessor-episode
binding work; it cannot be bypassed by changing old root metadata.
