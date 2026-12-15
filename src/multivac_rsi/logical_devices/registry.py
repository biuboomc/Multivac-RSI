"""Discovery, Component/Collection resolution, permission intersection, and binding for Logical Devices.

See ``docs/RFC_LOGICAL_DEVICES.md`` §3.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence

from multivac_rsi.logical_devices.contracts import (
    ACCESS_MODES,
    AUDIENCES,
    BINDING_SCHEMA,
    BoundDevice,
    DeviceBindingSpec,
    DeviceConfigError,
    DeviceProvider,
    EffectiveGrant,
    GrantSpec,
    LogicalDevice,
    ManagedOperations,
    is_reserved_managed_capability,
    sanitize_public_mapping,
    sha256_canonical,
    valid_identifier,
    validate_descriptor,
)

ENTRY_POINT_GROUP = "multivac_rsi.logical_devices"
ProviderFactory = Callable[[], DeviceProvider] | DeviceProvider


def _as_provider(factory_or_provider: ProviderFactory) -> DeviceProvider:
    if isinstance(factory_or_provider, DeviceProvider):
        return factory_or_provider
    if callable(factory_or_provider):
        obj = factory_or_provider()
        if isinstance(obj, DeviceProvider):
            return obj
    raise DeviceConfigError("logical device factory must produce a DeviceProvider", code="invalid_provider")


class LogicalDeviceRegistry:
    """Trusted discovery and registration table for logical device providers.

    Discovers providers from the ``multivac_rsi.logical_devices`` entry-point group
    and optional programmatic registrations. Rejects duplicate provider names at
    registration/discovery time and never allocates compute during discovery.
    """

    def __init__(self, *, load_entry_points: bool = True) -> None:
        self._lock = threading.RLock()
        self._providers: dict[str, ProviderFactory] = {}
        self._load_entry_points = load_entry_points

    def register(self, name: str, provider: ProviderFactory) -> None:
        valid_identifier(name, "provider name")
        with self._lock:
            if name in self._providers:
                raise DeviceConfigError(
                    f"duplicate logical device provider registration: {name!r}",
                    code="duplicate_provider",
                )
            self._providers[name] = provider

    def unregister(self, name: str) -> None:
        with self._lock:
            self._providers.pop(name, None)

    @contextmanager
    def scoped(self, providers: Mapping[str, ProviderFactory]) -> Iterator[None]:
        """Temporarily register providers for bounded tests/runs, restoring on exit."""
        with self._lock:
            previous = dict(self._providers)
            try:
                for name, prov in providers.items():
                    self.register(name, prov)
                yield
            finally:
                self._providers = previous

    def _entry_point_providers(self) -> dict[str, Any]:
        if not self._load_entry_points:
            return {}
        found: dict[str, Any] = {}
        eps = metadata.entry_points()
        group = eps.select(group=ENTRY_POINT_GROUP) if hasattr(eps, "select") else eps.get(ENTRY_POINT_GROUP, ())
        for entry in group:
            name = str(getattr(entry, "name", "") or "")
            if not name:
                continue
            if name in found:
                raise DeviceConfigError(
                    f"duplicate logical device entry point name: {name!r}",
                    code="duplicate_provider",
                )
            found[name] = entry
        return found

    def available_providers(self) -> list[str]:
        with self._lock:
            ep_names = set(self._entry_point_providers())
            return sorted(set(self._providers) | ep_names)

    def get_provider(self, name: str) -> DeviceProvider:
        valid_identifier(name, "provider")
        with self._lock:
            ep_map = self._entry_point_providers()
            if name in self._providers and name in ep_map:
                raise DeviceConfigError(
                    f"conflicting logical device provider name {name!r} (registered and entry point)",
                    code="duplicate_provider",
                )
            if name in self._providers:
                return _as_provider(self._providers[name])
            if name in ep_map:
                return _as_provider(ep_map[name].load())
        raise DeviceConfigError(f"unknown logical device provider {name!r}", code="unknown_provider")

    def resolve_member(self, provider_name: str, member: str | None) -> tuple[DeviceProvider, str, Mapping[str, Any]]:
        """Resolve a Component (single member, optional ``member``) or Collection (explicit ``member`` required)."""
        provider = self.get_provider(provider_name)
        raw_members = provider.members()
        if not isinstance(raw_members, Mapping) or not raw_members:
            raise DeviceConfigError(
                f"provider {provider_name!r} returned an empty or invalid members index",
                code="invalid_provider",
            )
        members = {str(k): dict(v) if isinstance(v, Mapping) else {} for k, v in raw_members.items()}
        if len(members) == 1:
            sole_name = next(iter(members))
            if member is None:
                return provider, sole_name, members[sole_name]
            if member != sole_name:
                raise DeviceConfigError(
                    f"provider {provider_name!r} has only member {sole_name!r}, not {member!r}",
                    code="unknown_member",
                )
            return provider, sole_name, members[sole_name]

        # Collection (> 1 member): explicit member selection is mandatory (never whole-collection grant!)
        if member is None:
            raise DeviceConfigError(
                f"provider {provider_name!r} is a Collection ({len(members)} members); "
                f"explicit 'member' selection is required (available: {', '.join(sorted(members))})",
                code="member_required",
            )
        if member not in members:
            raise DeviceConfigError(
                f"provider {provider_name!r} has no member {member!r} "
                f"(available: {', '.join(sorted(members))})",
                code="unknown_member",
            )
        return provider, member, members[member]


# ------------------------------------------------------------------ Binding & Permission Intersection

def parse_binding_specs(raw_bindings: Sequence[Mapping[str, Any]]) -> tuple[DeviceBindingSpec, ...]:
    """Parse raw JSON ``logical_devices`` list into validated :class:`DeviceBindingSpec` objects."""
    if not isinstance(raw_bindings, (list, tuple)):
        raise DeviceConfigError("logical_devices must be a list", code="invalid_config")
    specs: list[DeviceBindingSpec] = []
    seen_ids: set[str] = set()
    allowed_binding_keys = {"device_id", "provider", "member", "grants", "options"}
    allowed_grant_keys = {"capability_id", "mode", "audience", "split", "limits", "required"}

    for idx, entry in enumerate(raw_bindings):
        if not isinstance(entry, Mapping):
            raise DeviceConfigError(f"logical_devices[{idx}] must be an object", code="invalid_config")
        unknown_b = sorted(set(entry.keys()) - allowed_binding_keys)
        if unknown_b:
            raise DeviceConfigError(
                f"logical_devices[{idx}] has unknown fields: {', '.join(unknown_b)}",
                code="invalid_config",
            )
        dev_id = valid_identifier(entry.get("device_id"), f"logical_devices[{idx}].device_id")
        if dev_id in seen_ids:
            raise DeviceConfigError(f"duplicate logical device_id {dev_id!r}", code="duplicate_device_id")
        seen_ids.add(dev_id)

        raw_grants = entry.get("grants")
        if not isinstance(raw_grants, (list, tuple)) or not raw_grants:
            raise DeviceConfigError(f"logical_devices[{idx}].grants must be a non-empty list", code="empty_grants")
        grants: list[GrantSpec] = []
        seen_grant_keys: set[tuple[str, str]] = set()
        for gidx, g in enumerate(raw_grants):
            if not isinstance(g, Mapping):
                raise DeviceConfigError(f"logical_devices[{idx}].grants[{gidx}] must be an object", code="invalid_grant")
            unknown_g = sorted(set(g.keys()) - allowed_grant_keys)
            if unknown_g:
                raise DeviceConfigError(
                    f"logical_devices[{idx}].grants[{gidx}] has unknown fields: {', '.join(unknown_g)}",
                    code="invalid_grant",
                )
            spec = GrantSpec(
                capability_id=g.get("capability_id"),
                mode=g.get("mode"),
                audience=g.get("audience"),
                split=g.get("split"),
                limits=dict(g.get("limits") or {}),
                required=bool(g.get("required", True)),
            )
            gk = (spec.capability_id, spec.audience)
            if gk in seen_grant_keys:
                raise DeviceConfigError(
                    f"duplicate grant for ({spec.capability_id!r}, {spec.audience!r}) on device {dev_id!r}",
                    code="duplicate_grant",
                )
            seen_grant_keys.add(gk)
            grants.append(spec)

        options = entry.get("options") or {}
        if not isinstance(options, Mapping):
            raise DeviceConfigError(f"logical_devices[{idx}].options must be an object", code="invalid_config")
        specs.append(
            DeviceBindingSpec(
                device_id=dev_id,
                provider=entry.get("provider"),
                member=entry.get("member"),
                grants=tuple(grants),
                options=dict(options),
            )
        )
    return tuple(specs)


def _intersect_limits(
    requested: Mapping[str, Any],
    *ceilings: Mapping[str, Any] | None,
    label: str,
) -> dict[str, Any]:
    """Take minimum of numeric limits across all ceilings; reject explicit requests exceeding a ceiling."""
    effective: dict[str, Any] = {}
    for ceiling in ceilings:
        if not isinstance(ceiling, Mapping):
            continue
        for k, v in ceiling.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                effective[k] = v
                continue
            if k in effective and isinstance(effective[k], (int, float)) and not isinstance(effective[k], bool):
                effective[k] = min(effective[k], v)
            else:
                effective[k] = v

    for k, v in requested.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            if k in effective and effective[k] != v:
                raise DeviceConfigError(f"{label}: limit {k!r}={v!r} violates ceiling {effective[k]!r}", code="limit_exceeded")
            effective[k] = v
            continue
        if v < 0:
            raise DeviceConfigError(f"{label}: limit {k!r} must be non-negative", code="invalid_limit")
        if k in effective and isinstance(effective[k], (int, float)) and not isinstance(effective[k], bool):
            if v > effective[k]:
                raise DeviceConfigError(
                    f"{label}: requested limit {k!r}={v} exceeds allowed ceiling {effective[k]}",
                    code="limit_exceeded",
                )
            effective[k] = min(effective[k], v)
        else:
            effective[k] = v
    return effective


def _check_policy_rule(
    policy: Mapping[str, Any] | None,
    *,
    policy_name: str,
    provider: str,
    member: str,
    grant: GrantSpec,
) -> Mapping[str, Any] | None:
    """Validate grant against an optional site or task policy mapping; return ceiling limits if allowed."""
    if policy is None:
        return None
    if not isinstance(policy, Mapping):
        raise DeviceConfigError(f"{policy_name} must be an object", code="invalid_policy")
    allowed_providers = policy.get("providers")
    if allowed_providers is not None:
        if provider not in allowed_providers:
            raise DeviceConfigError(
                f"{policy_name} does not allow logical device provider {provider!r}",
                code="policy_denied",
            )
    rules = policy.get("grants")
    if rules is None:
        return None
    if not isinstance(rules, (list, tuple)):
        raise DeviceConfigError(f"{policy_name}.grants must be a list", code="invalid_policy")

    # Find matching allow rule (default-deny when rules list is supplied!)
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        if rule.get("provider") not in (None, provider):
            continue
        if rule.get("member") not in (None, member):
            continue
        if rule.get("capability_id") not in (None, grant.capability_id):
            continue
        modes = rule.get("modes") or ([rule["mode"]] if rule.get("mode") else None)
        if modes is not None and grant.mode not in modes:
            continue
        audiences = rule.get("audiences") or ([rule["audience"]] if rule.get("audience") else None)
        if audiences is not None and grant.audience not in audiences:
            continue
        splits = rule.get("splits") or ([rule["split"]] if rule.get("split") else None)
        if splits is not None and grant.split not in splits:
            continue
        return rule.get("limits") if isinstance(rule.get("limits"), Mapping) else {}

    raise DeviceConfigError(
        f"{policy_name} denies grant ({provider}/{member} {grant.capability_id} "
        f"mode={grant.mode} audience={grant.audience} split={grant.split})",
        code="policy_denied",
    )


@dataclass(frozen=True)
class BoundDeviceSet:
    """Immutable, Host-owned set of bound logical devices for one run."""

    devices: Mapping[str, BoundDevice]
    binding_digest: str
    summary: Mapping[str, Any]
    _closed: list[bool] = field(default_factory=lambda: [False], repr=False, compare=False)

    def get(self, device_id: str) -> BoundDevice | None:
        return self.devices.get(device_id)

    def all_devices(self) -> tuple[BoundDevice, ...]:
        return tuple(self.devices.values())

    def close(self) -> None:
        """Idempotent teardown; each bound device cleans only its own resources."""
        if self._closed[0]:
            return
        self._closed[0] = True
        for bound in self.devices.values():
            try:
                bound.device.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup across all bound devices
                pass


def resolve_bindings(
    bindings: Sequence[DeviceBindingSpec] | Sequence[Mapping[str, Any]],
    *,
    registry: LogicalDeviceRegistry,
    site_policy: Mapping[str, Any] | None = None,
    task_policy: Mapping[str, Any] | None = None,
    site_options: Mapping[str, Mapping[str, Any]] | None = None,
    host_services: Mapping[str, Any] | None = None,
) -> BoundDeviceSet:
    """Resolve, preflight, and bind logical devices before Agent startup (fail-closed)."""
    specs = (
        tuple(bindings)
        if bindings and isinstance(bindings[0], DeviceBindingSpec)
        else parse_binding_specs(bindings)  # type: ignore[arg-type]
    )
    bound_map: dict[str, BoundDevice] = {}
    opened: list[LogicalDevice] = []

    try:
        for spec in specs:
            if spec.device_id in bound_map:
                raise DeviceConfigError(f"duplicate logical device_id {spec.device_id!r}", code="duplicate_device_id")

            provider, member_name, member_meta = registry.resolve_member(spec.provider, spec.member)
            # Merge trusted site options + non-secret binding options + host_services
            merged_opts: dict[str, Any] = {}
            if site_options and spec.provider in site_options and isinstance(site_options[spec.provider], Mapping):
                merged_opts.update(site_options[spec.provider])
            if site_options and spec.device_id in site_options and isinstance(site_options[spec.device_id], Mapping):
                merged_opts.update(site_options[spec.device_id])
            merged_opts.update(spec.options)
            merged_opts["device_id"] = spec.device_id
            if host_services:
                merged_opts["_host_services"] = dict(host_services)

            device = provider.open(member_name, merged_opts)
            if not isinstance(device, LogicalDevice):
                raise DeviceConfigError(
                    f"provider {spec.provider!r} did not return a LogicalDevice",
                    code="invalid_device",
                )
            opened.append(device)

            raw_desc = validate_descriptor(device.describe())
            if raw_desc["device_id"] != spec.device_id:
                raise DeviceConfigError(
                    f"descriptor device_id {raw_desc['device_id']!r} does not match binding {spec.device_id!r}",
                    code="descriptor_mismatch",
                )
            cap_by_id = {c["capability_id"]: c for c in raw_desc["capabilities"]}

            effective_grants: list[EffectiveGrant] = []
            for g in spec.grants:
                cap = cap_by_id.get(g.capability_id)
                if cap is None:
                    raise DeviceConfigError(
                        f"device {spec.device_id!r} ({spec.provider}/{member_name}) does not declare capability {g.capability_id!r}",
                        code="missing_capability",
                    )
                if g.mode not in cap["access_modes"]:
                    raise DeviceConfigError(
                        f"capability {g.capability_id!r} on device {spec.device_id!r} does not support access mode {g.mode!r}",
                        code="unsupported_access_mode",
                    )
                cap_splits = cap.get("splits")
                if isinstance(cap_splits, (list, tuple)) and cap_splits and g.split not in cap_splits:
                    raise DeviceConfigError(
                        f"capability {g.capability_id!r} on device {spec.device_id!r} does not allow split {g.split!r}",
                        code="unsupported_split",
                    )
                if g.mode == "managed":
                    if is_reserved_managed_capability(g.capability_id):
                        raise DeviceConfigError(
                            f"capability {g.capability_id!r} is reserved and may not be dispatched via managed device.call",
                            code="reserved_capability",
                        )
                    if not isinstance(device, ManagedOperations):
                        raise DeviceConfigError(
                            f"device {spec.device_id!r} grants managed capability {g.capability_id!r} "
                            "but does not implement ManagedOperations",
                            code="missing_executor",
                        )
                elif g.mode == "leased":
                    leased_entry = cap.get("leased_entry")
                    if not isinstance(leased_entry, Mapping) or not leased_entry.get("operations"):
                        raise DeviceConfigError(
                            f"device {spec.device_id!r} grants leased capability {g.capability_id!r} "
                            "but declares no leased_entry binding",
                            code="missing_leased_entry",
                        )

                # Check device-level allowed splits / audiences if declared
                cap_splits = cap.get("allowed_splits")
                if cap_splits is not None and g.split not in cap_splits:
                    raise DeviceConfigError(
                        f"capability {g.capability_id!r} on device {spec.device_id!r} does not allow split {g.split!r}",
                        code="split_denied",
                    )
                cap_audiences = cap.get("allowed_audiences")
                if cap_audiences is not None and g.audience not in cap_audiences:
                    raise DeviceConfigError(
                        f"capability {g.capability_id!r} on device {spec.device_id!r} does not allow audience {g.audience!r}",
                        code="audience_denied",
                    )

                site_limits = _check_policy_rule(
                    site_policy, policy_name="site_policy", provider=spec.provider, member=member_name, grant=g
                )
                task_limits = _check_policy_rule(
                    task_policy, policy_name="task_policy", provider=spec.provider, member=member_name, grant=g
                )
                dev_limits = cap.get("limits") if isinstance(cap.get("limits"), Mapping) else None
                eff_limits = _intersect_limits(
                    g.limits,
                    dev_limits,
                    site_limits,
                    task_limits,
                    label=f"{spec.device_id}.{g.capability_id}",
                )

                obs_sources = tuple(str(s) for s in (cap.get("observation_sources") or ()))
                effective_grants.append(
                    EffectiveGrant(
                        capability_id=cap["capability_id"],
                        version=cap["version"],
                        family=cap["family"],
                        mode=g.mode,
                        audience=g.audience,
                        split=g.split,
                        limits=eff_limits,
                        input_schema=cap["input_schema"],
                        result_schema=cap["result_schema"],
                        completion_criteria=cap["completion_criteria"],
                        cancellation_supported=bool(cap.get("cancellation_supported", False)),
                        observation_sources=obs_sources,
                        leased_entry=dict(cap["leased_entry"]) if isinstance(cap.get("leased_entry"), Mapping) else None,
                    )
                )

            bound_map[spec.device_id] = BoundDevice(
                device_id=spec.device_id,
                provider=spec.provider,
                member=member_name,
                device_class=raw_desc["device_class"],
                descriptor_revision=raw_desc["descriptor_revision"],
                device=device,
                grants=tuple(effective_grants),
                raw_descriptor=raw_desc,
            )
    except Exception:
        for dev in opened:
            try:
                dev.close()
            except Exception:
                pass
        raise

    summary_devices = []
    for dev_id in sorted(bound_map):
        b = bound_map[dev_id]
        summary_devices.append({
            "device_id": b.device_id,
            "provider": b.provider,
            "member": b.member,
            "device_class": b.device_class,
            "descriptor_revision": b.descriptor_revision,
            "grants": [
                {
                    "capability_id": g.capability_id,
                    "version": g.version,
                    "family": g.family,
                    "mode": g.mode,
                    "audience": g.audience,
                    "split": g.split,
                    "limits": sanitize_public_mapping(g.limits),
                }
                for g in b.grants
            ],
        })
    summary = {
        "schema_version": BINDING_SCHEMA,
        "devices": summary_devices,
    }
    digest = "sha256:" + sha256_canonical(summary)
    summary["binding_digest"] = digest
    return BoundDeviceSet(devices=bound_map, binding_digest=digest, summary=summary)
