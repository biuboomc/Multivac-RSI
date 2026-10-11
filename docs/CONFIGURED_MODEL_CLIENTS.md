# Configured Host model clients

`configured_model_client(host, driver_spec, transport)` is a trusted Host context
manager. Agent stream proxies and Host-side Monitor clients now use the same
bound-plugin negotiation, deployment/process guard, token admission, measured
settlement and uncertain-use reservation. It yields the existing
`OpenAICompatibleDriver`; it does not change model selection, prompt semantics
or generation limits and does not expose credentials to a worker.

The transport uses the existing `budgeted_proxy` configuration envelope, though
the trusted direct-client context does not create a network proxy. Supply an
explicit `bounds_plugin` and immutable evidence options; optionally select this
Host's registered `service_binding` and process identity guard. Unknown routes
still require independently reviewed request bounds. A missing terminal token
receipt retains its conservative reservation, rather than reporting zero use.

AAR can opt into this client with `task_setup.options.monitor_transport` while
keeping its configured `monitor_driver`. Bound capability failures happen
before the monitor makes a provider call. The task setup owns the context and
closes it during cleanup. The old transport remains for historical compatibility;
it does not satisfy the final cumulative-use acceptance requirement.

This is a common mechanism usable by other task plugins. AAR can also select
`judge_transport`; all mapped judge models negotiate before HEVAL allocation,
and the native provider retains its YES/NO suffix, temperature0, output allowance
and separate provider-attempt journal. Each actual request additionally uses the
root token admission/settlement path. Missing terminal usage aborts without a
paid retry and retains its conservative reservation. Legacy transports remain
for historical compatibility and do not prove all-role metering.

The interfaces and failure paths are tested; fresh AAR acceptance still requires
verified route-bound evidence for its fixed monitor/judge models. Neither complete
all-role accounting nor a fresh AAR experiment is claimed. Fixed judge models
and prompts have not been replaced with the temporary Agent Driver.
