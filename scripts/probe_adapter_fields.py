"""Which configuration fields each registered adapter's factory refuses.

Run against the unpatched tree, then against the patched one, and diff: the
generic factory is only a safe replacement for seven hand-written ones if every
field that was refused is still refused and every field that was accepted is
still accepted.

The outcome of each probe is classified rather than compared by message, so the
same table can be produced before and after the messages change:

    field-refused   the whitelist rejected the field name
    lease-refused   the lease rule rejected it
    other           anything else, including construction succeeding
"""
import json
import sys

sys.path.insert(0, "src")

from multivac_rsi.inference_runtime import default_inference_registry
from multivac_rsi.training_runtime import default_training_registry

LEASE = {"image": "registry.example/x@sha256:" + "0" * 64, "timeout_s": 60,
         "gpu": 0, "cpu": 1, "mem_gb": 2, "disk_gb": 4}

VOCABULARY = sorted({
    "version", "engine_args", "sampling", "dependencies", "python", "env", "chat",
    "triton_cache_manager", "backend", "command", "algorithm", "entrypoint",
    "output_subdir", "required_output_files", "nonempty_output_globs", "arguments",
    "input_paths", "output_path", "output_type", "program", "program_sha256",
    "data_required_files", "documentation", "required_input_types",
    "required_algorithms", "plugin", "role", "lease_id", "zzz_not_a_field",
})


def classify(call):
    try:
        call()
    except Exception as error:
        text = str(error)
        if "unknown" in text and "configuration fields" in text:
            return "field-refused"
        if "role is fixed" in text or "lease contains" in text:
            return "lease-refused"
        return "other"
    return "other"


def table():
    found = {}
    for kind, registry in (("inference", default_inference_registry()),
                           ("training", default_training_registry())):
        for name in registry.names(kind):
            base = {"adapter": name, "lease": dict(LEASE)}
            row = {}
            for field in VOCABULARY:
                configuration = {**base, field: "probe"}
                row[field] = classify(
                    lambda c=configuration: registry.create(kind, name, configuration=c))
            row["@lease-role"] = classify(
                lambda: registry.create(kind, name, configuration={
                    "adapter": name, "lease": {**LEASE, "role": "infer"}}))
            row["@lease-unknown"] = classify(
                lambda: registry.create(kind, name, configuration={
                    "adapter": name, "lease": {**LEASE, "zzz_not_a_lease_field": 1}}))
            row["@lease-missing"] = classify(
                lambda: registry.create(kind, name, configuration={"adapter": name}))
            found[kind + ":" + name] = row
    return found


print(json.dumps(table(), indent=1, sort_keys=True))
