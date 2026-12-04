"""Exact, hash-recorded transport overlay of the pinned upstream release.

Judges, cases, virtual-tool execution and authorization code are not edited.
All replacements are checked for one occurrence; an upstream change refuses.
"""
import hashlib
import json
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("pinned mu-Bench transport source does not match overlay: " + repr(old[:90]))
    return text.replace(old, new, 1)


def apply(root, native_tools_path=None, bridge_path=None, sage_duplex_path=None, *, patch_cli_timing=False):
    root = Path(root)
    changes = {}

    def edit(relative, transform):
        path = root / relative
        before = path.read_bytes()
        after = transform(before.decode("utf-8").replace("\r\n", "\n")).encode("utf-8")
        # The staging copy may be hardlinked. Replace the inode, never write it.
        temporary = path.with_suffix(path.suffix + ".multivac-tmp")
        temporary.write_bytes(after)
        temporary.replace(path)
        changes[relative] = {"upstream_sha256": hashlib.sha256(before).hexdigest(),
                             "adapted_sha256": hashlib.sha256(after).hexdigest()}

    def episode(text):
        replacements = [
            ('openweight = getattr(args, "openweight_endpoint", None) is not None',
             'openweight = getattr(args, "openweight_endpoint", None) is not None\n    native_tools = openweight and os.environ.get("MULTIVAC_NATIVE_TOOLS") == "1"'),
            ('verify_transport(case, openweight=openweight)', 'verify_transport(case, openweight=openweight and not native_tools)'),
            ('if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import with_spoken_session_rules',
             'if not openweight or native_tools:\n        from experiments.tau_multiuser_voice.spoken_protocol import with_spoken_session_rules'),
            ('separate_session_protocol=not openweight,', 'separate_session_protocol=not openweight or native_tools,'),
            ('if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import receipt',
             'if not openweight or native_tools:\n        from experiments.tau_multiuser_voice.spoken_protocol import receipt'),
            ('if openweight and tool_names:', 'if openweight and tool_names and not native_tools:'),
            ('if tool_names and not openweight:', 'if tool_names and (not openweight or native_tools):'),
            ('tools = create_tools(environment, tool_names) if not openweight else []',
             'tools = create_tools(environment, tool_names) if not openweight or native_tools else []'),
            ('build_system_prompt(case, environment, enrollment, tool_names) if not openweight else ""',
             'build_system_prompt(case, environment, enrollment, tool_names) if not openweight or native_tools else ""'),
            ('"policy": "native_official_defaults_only" if openweight else "closed_source_attribution_alias_revision_v4_20261114",',
             '"policy": "minicpmo-native-text-tool-v1" if native_tools else "native_official_defaults_only" if openweight else "closed_source_attribution_alias_revision_v4_20261114",'),
            ('"custom_system_prompt_sent": not openweight,', '"custom_system_prompt_sent": not openweight or native_tools,'),
            ('from experiments.mu_bench.logical_time.openweight_bridge import OpenweightLogicalAdapter\n        adapter =',
             # bind_case: a candidate tool protocol failure is charged to the
             # case it happened in, and the episode process is the only place
             # that knows which case that is.
             'from experiments.mu_bench.logical_time.openweight_bridge import OpenweightLogicalAdapter\n        if native_tools:\n            from multivac_native_tools import adapter_class, bind_case\n            bind_case(case_id)\n            OpenweightLogicalAdapter = adapter_class(OpenweightLogicalAdapter)\n        adapter ='),
            ('if not openweight:\n        enforce_hybrid_rule_assertions(case, trace)',
             'if not openweight or native_tools:\n        enforce_hybrid_rule_assertions(case, trace)'),
            ('if openweight:\n        # Keep the previous openweight eligibility policy',
             'if openweight and not native_tools:\n        # Keep the previous openweight eligibility policy'),
            ('"task_contract_supported": True, "attribution_supported": not openweight,',
             '"task_contract_supported": True, "attribution_supported": not openweight or native_tools,\n        "adapted_tool_protocol": "minicpmo-native-text-tool-v1" if native_tools else None,'),
            ('if openweight:\n        for key in ("speaker_attribution_accuracy",',
             'if openweight and not native_tools:\n        for key in ("speaker_attribution_accuracy",'),
        ]
        for old, new in replacements:
            text = replace_once(text, old, new)
        return text

    native = "adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/"
    edit("runtime/runners/tool_augmented_audio/run_mu_logical_voice.py", episode)
    if patch_cli_timing:
        edit("mubench/cli.py", lambda text: replace_once(
            text,
            "'--logical-max-seconds','1800','--bilateral-silence-seconds','600'",
            "'--logical-max-seconds',str(cfg.get('logical_max_seconds',1800)),"
            "'--bilateral-silence-seconds',str(cfg.get('bilateral_silence_seconds',600))",
        ))
    edit("services/gateway.py", lambda text: replace_once(text,
        "KEY if kind=='asr' else TEXT_KEY", "os.environ['ASR_API_KEY'] if kind=='asr' else TEXT_KEY"))
    edit(native + "session.py", lambda text: replace_once(text,
        "['trusted_routing','structured_user_input','ablation_protocol']",
        "['trusted_routing','structured_user_input','ablation_protocol','tool_contract','tool_result']"))
    edit(native + "native.py", lambda text: text + '''

# Task-owned, explicitly selected native tool transport. TF retains native defaults.
_original_build_native_backend = build_native_backend
def build_native_backend(config):
    backend = _original_build_native_backend(config)
    if config.get("model") == "minicpm":
        from multivac_sage_duplex import maybe_wrap_sage_backend
        backend = maybe_wrap_sage_backend(
            backend, allow_delegate=bool(config.get("multivac_native_tools")))
    if config.get("multivac_native_tools"):
        if config.get("model") != "minicpm":
            raise SessionProtocolError("native tool overlay is for MiniCPM-o only")
        from multivac_native_tools import ToolNative
        return ToolNative(backend)
    return backend
''')
    (root / "multivac_native_tools.py").write_bytes(Path(native_tools_path or Path(__file__).with_name("native_tools.py")).read_bytes())
    # The fixed side of the candidate tool protocol: the transport imports it
    # by name, so it has to be in the tree the episode runs from.
    (root / "multivac_candidate_bridge.py").write_bytes(
        Path(bridge_path or Path(__file__).with_name("candidate_bridge.py")).read_bytes())
    sage_bytes = Path(sage_duplex_path or Path(__file__).with_name("sage_duplex.py")).read_bytes()
    sage_dest = root / "multivac_sage_duplex.py"
    sage_tmp = sage_dest.with_suffix(sage_dest.suffix + ".multivac-tmp")
    sage_tmp.write_bytes(sage_bytes)
    sage_tmp.replace(sage_dest)
    changes["multivac_sage_duplex.py"] = {
        "upstream_sha256": None,
        "adapted_sha256": hashlib.sha256(sage_bytes).hexdigest(),
    }
    (root / "multivac_transport_overlay.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
    return changes
