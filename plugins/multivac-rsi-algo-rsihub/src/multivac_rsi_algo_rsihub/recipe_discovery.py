"""Dynamic upstream RSIHub recipe discovery and stdlib-safe YAML parsing."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
from importlib import metadata
import importlib.util
import math
import os
from pathlib import Path
import re
import stat
import sys
from types import MappingProxyType
from typing import Any

UPSTREAM_ROOT_ENV = "RSIHUB_UPSTREAM_ROOT"
UPSTREAM_DIST_NAMES: tuple[str, ...] = ("rsihub", "evolve")
UPSTREAM_MODULE_NAMES: tuple[str, ...] = ("evolve", "rsihub")

CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "select",
    "rollout",
    "analyze",
    "mutate",
    "novelty",
    "validate",
    "reflect",
    "gate",
    "record",
)
REQUIRED_STAGES: frozenset[str] = frozenset({"select", "rollout", "mutate", "gate", "record"})
KNOWN_STAGES: frozenset[str] = frozenset(CANONICAL_STAGE_ORDER)

_RECIPE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_PYPROJECT_VERSION_RE = re.compile(
    r'^\s*version\s*=\s*["\']([^"\']+)["\']\s*$',
    re.MULTILINE,
)


@dataclass(frozen=True)
class UpstreamRecipeSpec:
    """Metadata and operator pipeline parsed from an upstream recipe evolve.yaml."""

    name: str
    recipe_dir: Path
    config_path: Path
    stage_operators: Mapping[str, str]
    stage_configs: Mapping[str, Mapping[str, Any]]
    surface_include: tuple[str, ...]
    surface_exclude: tuple[str, ...]
    experiment: Mapping[str, Any]
    library_operators: Mapping[str, tuple[str, ...]] = MappingProxyType({})


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
                return line[:idx]
    return line


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    depth_brace = 0
    depth_bracket = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif ch == "}":
            depth_brace -= 1
            buf.append(ch)
        elif ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif ch == "]":
            depth_bracket -= 1
            buf.append(ch)
        elif ch == "," and depth_brace == 0 and depth_bracket == 0:
            part = "".join(buf).strip()
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
    if depth_brace != 0 or depth_bracket != 0 or in_single or in_double:
        raise ValueError(f"unbalanced YAML flow expression: {inner!r}")
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_key_colon(text: str) -> int:
    depth_brace = 0
    depth_bracket = 0
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1
        elif ch == ":" and depth_brace == 0 and depth_bracket == 0:
            nxt = text[idx + 1] if idx + 1 < len(text) else ""
            if nxt == "" or nxt.isspace():
                return idx
    return -1


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return None
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            colon = _find_key_colon(item)
            if colon < 0:
                raise ValueError(f"invalid YAML flow mapping entry: {item!r}")
            k = str(_parse_scalar(item[:colon]))
            v = _parse_scalar(item[colon + 1 :])
            out[k] = v
        return out
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_flow_items(inner)]
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        return bytes(inner, "utf-8").decode("unicode_escape")
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")
    lower = val.lower()
    if lower in ("null", "~"):
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val)
    if re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", val):
        parsed_f = float(val)
        if not math.isfinite(parsed_f):
            raise ValueError(f"non-finite float in YAML: {val!r}")
        return parsed_f
    return val


def _parse_yaml_stdlib(text: str) -> Any:
    """Parse the YAML subset used by upstream evolve.yaml files without PyYAML."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        if cleaned.strip() in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError("tabs are not allowed in YAML indentation")
        lines.append((indent, cleaned[indent:]))

    if not lines:
        return {}

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        indent, content = lines[idx]
        if content == "-" or content.startswith("- "):
            seq: list[Any] = []
            while idx < len(lines):
                cur_indent, cur_content = lines[idx]
                if cur_indent < min_indent or cur_indent != indent:
                    break
                if not (cur_content == "-" or cur_content.startswith("- ")):
                    break
                rest = cur_content[1:].strip()
                idx += 1
                if not rest:
                    if idx < len(lines) and lines[idx][0] > indent:
                        val, idx = _parse_block(idx, lines[idx][0])
                        seq.append(val)
                    else:
                        seq.append(None)
                else:
                    colon = _find_key_colon(rest)
                    if colon >= 0 and not rest.startswith("{") and not rest.startswith("["):
                        k = str(_parse_scalar(rest[:colon]))
                        v_str = rest[colon + 1 :].strip()
                        item_map: dict[str, Any] = {}
                        if v_str:
                            item_map[k] = _parse_scalar(v_str)
                        elif idx < len(lines) and lines[idx][0] > indent:
                            item_map[k], idx = _parse_block(idx, lines[idx][0])
                        else:
                            item_map[k] = None
                        if idx < len(lines) and lines[idx][0] > indent:
                            extra, idx = _parse_block(idx, lines[idx][0])
                            if isinstance(extra, dict):
                                item_map.update(extra)
                        seq.append(item_map)
                    else:
                        seq.append(_parse_scalar(rest))
            return seq, idx

        mapping: dict[str, Any] = {}
        while idx < len(lines):
            cur_indent, cur_content = lines[idx]
            if cur_indent < min_indent or cur_indent != indent:
                break
            if cur_content == "-" or cur_content.startswith("- "):
                break
            colon = _find_key_colon(cur_content)
            if colon < 0:
                raise ValueError(f"expected YAML mapping entry, got: {cur_content!r}")
            key = str(_parse_scalar(cur_content[:colon]))
            rest = cur_content[colon + 1 :].strip()
            idx += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif idx < len(lines) and lines[idx][0] > indent:
                val, idx = _parse_block(idx, lines[idx][0])
                mapping[key] = val
            else:
                mapping[key] = None
        return mapping, idx

    parsed, next_idx = _parse_block(0, lines[0][0])
    if next_idx != len(lines):
        raise ValueError(f"unexpected trailing YAML content at item {next_idx}")
    return parsed


def parse_yaml_mapping(text: str) -> dict[str, Any]:
    """Parse YAML text into a dict, using PyYAML when installed or stdlib parser otherwise."""
    try:
        yaml_mod = importlib.import_module("yaml")
    except ImportError:
        yaml_mod = None
    if yaml_mod is not None and hasattr(yaml_mod, "safe_load"):
        data = yaml_mod.safe_load(text)
    else:
        data = _parse_yaml_stdlib(text)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError("evolve.yaml top-level document must be a mapping")
    return {str(k): v for k, v in data.items()}


def _read_pyproject_version(root: Path) -> str | None:
    pyproject = root / "pyproject.toml"
    try:
        st = pyproject.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return None
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_project = stripped == "[project]"
            continue
        if in_project:
            m = _PYPROJECT_VERSION_RE.match(line)
            if m:
                return m.group(1).strip() or None
    return None


def _scan_library_operators(library_dir: Path | None) -> Mapping[str, tuple[str, ...]]:
    if library_dir is None or not library_dir.is_dir():
        return MappingProxyType({})
    found: dict[str, tuple[str, ...]] = {}
    for stage in CANONICAL_STAGE_ORDER:
        stage_dir = library_dir / stage
        if not stage_dir.is_dir() or stage_dir.is_symlink():
            continue
        names: list[str] = []
        for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.suffix != ".py" or entry.name.startswith("_"):
                continue
            names.append(entry.stem)
        if names:
            found[stage] = tuple(names)
    return MappingProxyType(found)


def _load_recipe_spec(
    recipe_dir: Path,
    *,
    library_operators: Mapping[str, tuple[str, ...]],
) -> UpstreamRecipeSpec | None:
    name = recipe_dir.name
    if name.startswith(".") or name.startswith("_"):
        return None
    if not _RECIPE_NAME_RE.fullmatch(name):
        return None
    try:
        dir_st = recipe_dir.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(dir_st.st_mode) or not stat.S_ISDIR(dir_st.st_mode):
        return None
    cfg_path = recipe_dir / "evolve.yaml"
    try:
        cfg_st = cfg_path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(cfg_st.st_mode) or not stat.S_ISREG(cfg_st.st_mode):
        return None

    try:
        parsed = parse_yaml_mapping(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None

    raw_ops = parsed.get("operators")
    if not isinstance(raw_ops, Mapping):
        return None

    stage_operators: dict[str, str] = {}
    stage_configs: dict[str, Mapping[str, Any]] = {}
    for stage in CANONICAL_STAGE_ORDER:
        block = raw_ops.get(stage)
        if not isinstance(block, Mapping):
            continue
        op_name = block.get("operator")
        script_path = block.get("script")
        if isinstance(op_name, str) and op_name.strip():
            stage_operators[stage] = op_name.strip()
        elif isinstance(script_path, str) and script_path.strip():
            stage_operators[stage] = f"script:{Path(script_path).stem}"
        else:
            continue
        cfg = block.get("config")
        if isinstance(cfg, Mapping):
            stage_configs[stage] = MappingProxyType({str(k): v for k, v in cfg.items()})
        else:
            stage_configs[stage] = MappingProxyType({})

    if not stage_operators:
        return None

    raw_surface = parsed.get("surface")
    include_list: list[str] = []
    exclude_list: list[str] = []
    if isinstance(raw_surface, Mapping):
        raw_inc = raw_surface.get("include")
        if isinstance(raw_inc, (list, tuple)):
            include_list = [str(item).strip() for item in raw_inc if str(item).strip()]
        raw_exc = raw_surface.get("exclude")
        if isinstance(raw_exc, (list, tuple)):
            exclude_list = [str(item).strip() for item in raw_exc if str(item).strip()]

    raw_exp = parsed.get("experiment")
    exp_map = (
        MappingProxyType({str(k): v for k, v in raw_exp.items()})
        if isinstance(raw_exp, Mapping)
        else MappingProxyType({})
    )

    return UpstreamRecipeSpec(
        name=name,
        recipe_dir=recipe_dir,
        config_path=cfg_path,
        stage_operators=MappingProxyType(stage_operators),
        stage_configs=MappingProxyType(stage_configs),
        surface_include=tuple(include_list),
        surface_exclude=tuple(exclude_list),
        experiment=exp_map,
        library_operators=library_operators,
    )


def _scan_recipes_dir(
    recipes_dir: Path,
    *,
    library_dir: Path | None,
) -> dict[str, UpstreamRecipeSpec]:
    try:
        st = recipes_dir.lstat()
    except OSError:
        return {}
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return {}
    library_ops = _scan_library_operators(library_dir)
    discovered: dict[str, UpstreamRecipeSpec] = {}
    for entry in sorted(recipes_dir.iterdir(), key=lambda p: p.name):
        spec = _load_recipe_spec(entry, library_operators=library_ops)
        if spec is not None:
            discovered[spec.name] = spec
    return discovered


def _locate_from_root(root: Path) -> tuple[Path | None, Path | None, str | None]:
    if not root.exists() or not root.is_dir():
        return None, None, None
    for recipes_rel, library_rel in (
        (Path("recipes"), Path("library")),
        (Path("evolve") / "recipes", Path("evolve") / "library"),
    ):
        rdir = root / recipes_rel
        if rdir.is_dir() and not rdir.is_symlink():
            ldir = root / library_rel
            version = _read_pyproject_version(root)
            return rdir, (ldir if ldir.is_dir() and not ldir.is_symlink() else None), version
    return None, None, None


def _package_version(pkg: Any, repo_root: Path | None) -> str | None:
    for dist_name in UPSTREAM_DIST_NAMES:
        try:
            ver = metadata.version(dist_name)
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
        except metadata.PackageNotFoundError:
            continue
    raw_ver = getattr(pkg, "__version__", None)
    if isinstance(raw_ver, str) and raw_ver.strip():
        return raw_ver.strip()
    if repo_root is not None:
        return _read_pyproject_version(repo_root)
    return None


def _discover_from_package(pkg_name: str) -> tuple[Path | None, Path | None, str | None]:
    if pkg_name in sys.modules and sys.modules[pkg_name] is None:
        return None, None, None
    pkg: Any = None
    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:  # noqa: BLE001 - fail closed or inspect spec path if 3.12-only runtime
        if pkg_name in sys.modules and sys.modules[pkg_name] is None:
            return None, None, None
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ValueError, AttributeError):
            spec = None
        if spec is None:
            return None, None, None
        locations = list(spec.submodule_search_locations or ())
        if not locations and spec.origin:
            locations = [str(Path(spec.origin).resolve().parent)]
        for loc in locations:
            pkg_dir = Path(loc).resolve()
            for candidate_root in (pkg_dir, pkg_dir.parent, pkg_dir.parent.parent):
                rdir, ldir, ver = _locate_from_root(candidate_root)
                if rdir is not None:
                    return rdir, ldir, _package_version(None, candidate_root) or ver
        return None, None, None

    config_mod = None
    if pkg_name == "evolve":
        if "evolve.config" in sys.modules and sys.modules["evolve.config"] is None:
            config_mod = None
        else:
            try:
                config_mod = importlib.import_module("evolve.config")
            except Exception:  # noqa: BLE001
                config_mod = None

    for holder in (config_mod, pkg):
        if holder is None:
            continue
        recipe_root_fn = getattr(holder, "recipe_root", None)
        if callable(recipe_root_fn):
            try:
                rpath = Path(str(recipe_root_fn()))
            except Exception:  # noqa: BLE001
                rpath = None
            if rpath is not None and rpath.is_dir() and not rpath.is_symlink():
                lpath = None
                lib_root_fn = getattr(holder, "library_root", None)
                if callable(lib_root_fn):
                    try:
                        cand_l = Path(str(lib_root_fn()))
                        if cand_l.is_dir() and not cand_l.is_symlink():
                            lpath = cand_l
                    except Exception:  # noqa: BLE001
                        lpath = None
                if lpath is None:
                    sibling_l = rpath.parent / "library"
                    if sibling_l.is_dir() and not sibling_l.is_symlink():
                        lpath = sibling_l
                return rpath, lpath, _package_version(pkg, rpath.parent)
        for attr in ("RECIPES_DIR", "recipes_dir"):
            raw = getattr(holder, attr, None)
            if raw:
                rpath = Path(str(raw))
                if rpath.is_dir() and not rpath.is_symlink():
                    sibling_l = rpath.parent / "library"
                    lpath = sibling_l if sibling_l.is_dir() and not sibling_l.is_symlink() else None
                    return rpath, lpath, _package_version(pkg, rpath.parent)

    candidate_dirs: list[Path] = []
    pkg_file = getattr(pkg, "__file__", None)
    if pkg_file:
        pkg_dir = Path(str(pkg_file)).resolve().parent
        candidate_dirs.extend([pkg_dir, pkg_dir.parent, pkg_dir.parent.parent])
    for entry in getattr(pkg, "__path__", ()) or ():
        pdir = Path(str(entry)).resolve()
        candidate_dirs.extend([pdir, pdir.parent, pdir.parent.parent])
    seen: set[Path] = set()
    for cand_root in candidate_dirs:
        if cand_root in seen:
            continue
        seen.add(cand_root)
        rdir, ldir, ver = _locate_from_root(cand_root)
        if rdir is not None:
            return rdir, ldir, _package_version(pkg, cand_root) or ver
    return None, None, None


def discover_upstream_recipes() -> tuple[bool, str | None, dict[str, UpstreamRecipeSpec]]:
    """Dynamically discover upstream RSIHub recipes from env root or installed package.

    Fails closed (False, None, {}) when neither RSIHUB_UPSTREAM_ROOT nor an
    installed/importable upstream evolve/rsihub package with a valid recipes/
    directory is present.
    """
    env_root = str(os.environ.get(UPSTREAM_ROOT_ENV) or "").strip()
    if env_root:
        root = Path(env_root).expanduser()
        rdir, ldir, version = _locate_from_root(root)
        if rdir is None:
            return False, None, {}
        recipes = _scan_recipes_dir(rdir, library_dir=ldir)
        if not recipes:
            return False, None, {}
        return True, version, recipes

    for pkg_name in UPSTREAM_MODULE_NAMES:
        rdir, ldir, version = _discover_from_package(pkg_name)
        if rdir is not None:
            recipes = _scan_recipes_dir(rdir, library_dir=ldir)
            if recipes:
                return True, version, recipes

    return False, None, {}


__all__ = [
    "CANONICAL_STAGE_ORDER",
    "KNOWN_STAGES",
    "REQUIRED_STAGES",
    "UPSTREAM_ROOT_ENV",
    "UpstreamRecipeSpec",
    "discover_upstream_recipes",
    "parse_yaml_mapping",
]
