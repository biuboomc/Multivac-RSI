"""Registering a library's inference or training adapter from outside the platform.

Adapting a library used to mean editing the platform. ``default_inference_registry``
and ``default_training_registry`` each hand-wrote one closure per adapter, and each
closure imported from ``rsiplat.inferencers.<name>`` or ``rsiplat.trainers.<name>``,
hard-coded the set of configuration fields that adapter accepts, hard-coded which
lease fields are allowed, and fixed the lease role. Seven adapters, seven
near-identical closures, and an eighth library could not be reached at all without
releasing the platform again -- the same trap :mod:`rsiplat.plugin_reference` was
built to get operators, evaluations and task setups out of.

A configuration now says where its adapter's code is, in the ``plugin`` field every
other selection point already uses::

    {"adapter": "sglang"}                                        built in
    {"adapter": "fast", "plugin": "fast"}                        an installed entry point
    {"adapter": "fast", "plugin": "fast = my_dist.mod:Fast"}     an importable attribute
    {"adapter": "fast", "plugin": "fast = package:ad/f.py:Fast"} code the task package carries

The groups are ``rsiplat.inferencers`` and ``rsiplat.trainers``;
:mod:`rsiplat.plugin_reference` owns the grammar of all four forms and the rule that
a ``package:`` reference stays inside its package. The selection's name must be the
``adapter`` name, so one configuration cannot say it selects one adapter and load
another.

The part worth being careful about is what an outside adapter does *not* get to
decide. A registry entry is a factory and a factory may accept anything it likes, so
letting a plugin register a *factory* would have quietly moved the configuration
checks out of the platform and made "pluggable" mean "unchecked". So a selection
names the adapter **class**, and the platform builds the factory around it here.
Every refusal a built-in gets, an outside adapter gets and cannot decline:

* the lease role, which comes from the kind and is never read from configuration,
* that kind's lease-field rule,
* refusal of any configuration field the adapter has not declared,
* and, because this returns into the same ``*_adapter_from_config`` as before,
  ``AdapterRegistry.validate``'s contract methods, the capability type and name
  check, and the adapter's own ``validate_inputs`` / ``validate_result``.

What an outside adapter does supply is the declaration of which fields it accepts:
``CONFIGURATION_FIELDS`` on the class, plus ``CONFIGURATION_VERSIONED`` to say
whether it takes a pinned ``version``. An adapter that declares nothing accepts
nothing beyond the fixed fields, so forgetting the declaration costs that adapter
its options rather than costing the platform its checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from rsiplat.plugin_reference import resolve

#: ``plugin_reference`` group per adapter kind. An external distribution publishes
#: into these; the built-ins are registered directly and need no entry point.
GROUPS = {"inference": "rsiplat.inferencers", "training": "rsiplat.trainers"}

#: Configuration fields the platform reads for every adapter of a kind. ``version``
#: is not here: whether an adapter takes one is the adapter's declaration, so that
#: an adapter which takes none still has ``version`` refused.
FIXED = {"inference": frozenset({"adapter", "plugin", "lease", "required_input_types"}),
         "training": frozenset({"adapter", "plugin", "lease", "required_algorithms"})}

#: Resource fields an inference lease may carry. ``role`` is deliberately absent.
INFERENCE_LEASE_FIELDS = frozenset({"image", "timeout_s", "gpu", "gpu_mem_gb",
                                    "cpu", "mem_gb", "disk_gb"})

#: Names a declaration may never claim, because the platform binds them.
RESERVED = frozenset({"lease", "role", "adapter", "plugin"})


def _role(kind):
    from rsiplat.compute.lease import Role
    return {"inference": Role.INFER, "training": Role.TRAIN}[kind]


def declared_fields(adapter_class, kind):
    """The configuration fields ``adapter_class`` says it accepts.

    A declaration that is not a sequence of distinct non-empty strings, or that
    claims a name the platform binds, fails here rather than becoming a field
    nobody checks.
    """
    declared = getattr(adapter_class, "CONFIGURATION_FIELDS", ())
    if isinstance(declared, str) or not isinstance(declared, Sequence):
        raise TypeError("CONFIGURATION_FIELDS must be a sequence of field names")
    fields = tuple(declared)
    if any(not isinstance(name, str) or not name.strip() for name in fields):
        raise ValueError("CONFIGURATION_FIELDS must name nonempty strings")
    if len(set(fields)) != len(fields):
        raise ValueError("CONFIGURATION_FIELDS names one field twice")
    claimed = set(fields) & (RESERVED | FIXED[kind] | {"version"})
    if claimed:
        raise ValueError("CONFIGURATION_FIELDS cannot claim fields the platform binds: "
                         + ", ".join(sorted(claimed)))
    return fields


def adapter_factory(kind, adapter_class, *, label=""):
    """The factory the platform builds around one adapter class.

    This is the whole of what a built-in factory used to write by hand, and it is
    what an externally registered adapter gets too, so neither can be configured in
    a way the other refuses.
    """
    if kind not in GROUPS:
        raise KeyError("no adapter plugin kind " + repr(kind))
    if not isinstance(adapter_class, type):
        raise TypeError((label or "adapter plugin") + " must name a class, not "
                        + type(adapter_class).__name__
                        + "; the platform builds the factory around it")
    fields = declared_fields(adapter_class, kind)
    versioned = getattr(adapter_class, "CONFIGURATION_VERSIONED", True)
    if not isinstance(versioned, bool):
        raise TypeError("CONFIGURATION_VERSIONED must be a boolean")
    name = label or adapter_class.__name__
    allowed = FIXED[kind] | set(fields) | ({"version"} if versioned else set())

    def factory(configuration):
        unknown = set(configuration) - allowed
        if unknown:
            raise ValueError("unknown " + kind + " configuration fields for " + name
                             + ": " + ", ".join(sorted(unknown)))
        lease = configuration.get("lease")
        if kind == "inference":
            if not isinstance(lease, Mapping) or set(lease) - INFERENCE_LEASE_FIELDS:
                raise ValueError("inference role is fixed; lease contains only supported resource fields")
        elif not isinstance(lease, Mapping) or "role" in lease:
            raise ValueError("training lease contains resource fields; role is fixed")
        from rsiplat.compute.lease import LeaseSpec
        arguments = {field: configuration[field] for field in fields if field in configuration}
        if versioned:
            arguments["version"] = configuration["version"]
        return adapter_class(lease=LeaseSpec(role=_role(kind), **lease), **arguments)

    return factory


def register_class(registry, kind, name, adapter_class, *, plugin=""):
    """Register one adapter class under ``name``, built-in or not."""
    registry.register(kind, name, adapter_factory(kind, adapter_class, label=name),
                      metadata={"adapter_class": adapter_class.__module__ + ":"
                                                 + adapter_class.__qualname__,
                                **({"plugin": plugin, "group": GROUPS[kind]} if plugin else {})})
    return name


def register_plugin(registry, kind, selection, *, package_root=None):
    """Resolve one ``plugin`` selection and register the class it names.

    ``selection`` is a :mod:`rsiplat.plugin_reference` selection in any of its
    forms. Returns the registered name, which the caller holds to the configured
    ``adapter`` name.
    """
    if kind not in GROUPS:
        raise KeyError("no adapter plugin kind " + repr(kind))
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError(kind + " plugin must be a plugin reference selection")
    group = GROUPS[kind]
    entry, = resolve(group, (selection,), package_root=package_root,
                     missing="no installed " + group + " entry point")
    return register_class(registry, kind, entry.name, entry.load(), plugin=entry.value or entry.name)


def apply_plugin(registry, kind, configuration, *, package_root=None):
    """Register the configuration's ``plugin``, if it names one.

    A ``plugin`` for a name the registry already has is refused rather than
    shadowing it: a configuration that wants different code gives it a different
    adapter name, so a receipt naming ``sglang`` always means the same adapter.
    """
    selection = configuration.get("plugin")
    if selection is None:
        return None
    name = configuration.get("adapter", "")
    if name in registry.names(kind):
        raise ValueError(kind + " plugin names an adapter that is already registered: "
                         + str(name))
    registered = register_plugin(registry, kind, selection, package_root=package_root)
    if registered != name:
        raise ValueError(kind + " plugin selects " + registered + " but the adapter is "
                         + str(name))
    return registered
