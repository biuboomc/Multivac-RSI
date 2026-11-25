"""Filesystem observation adapter for the platform's versioned run artifacts.

The UI consumes this projection, never a ComputeBackend or an evaluator. Missing
or old observations remain unknown. File paths from receipts are not followed.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tarfile
import threading
import time

from multivac_rsi.monitoring.curves import step_chart
from multivac_rsi.monitoring.usage import cacheable, read_usage


DEFAULT_LAYOUT = {
    "compute_requests": ["control/*/*/compute/*/lease.json", "*/control/*/*/compute/*/lease.json"],
    "events": ["monitor_trajectory.jsonl", "gate_audit.jsonl"],
    "broker": ["heval/broker_state.json"],
    "receipts": ["heval/evaluation_runs/*/receipt.json", "formal_host/**/receipt.json"],
    "archives": ["agent_process/native_trace/session_evidence.tar.gz",
                 "control/resumes/*/agent_process/native_trace/session_evidence.tar.gz"],
    "native": ["control/monitor_native/*.jsonl"],
    "reports": ["control/monitor_result.json"],
}


def timestamp(value):
    try:
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return float(value) if math.isfinite(value) else None
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError, OverflowError):
        return None


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class RunStore:
    def __init__(self, roots, *, layout=None, metrics=None, score_views=None, stale_s=30, max_file_bytes=8 << 20):
        self.roots = tuple(Path(root).resolve() for root in roots)
        if not self.roots or any(not p.is_dir() for p in self.roots):
            raise ValueError("monitor roots must be existing directories")
        self.layout = {**DEFAULT_LAYOUT, **(layout or {})}
        if set(self.layout) != set(DEFAULT_LAYOUT):
            raise ValueError("unknown monitor source category")
        for patterns in self.layout.values():
            if not isinstance(patterns, list) or any(not isinstance(p, str) or Path(p).is_absolute()
                    or ".." in Path(p).parts or "\\" in p for p in patterns):
                raise ValueError("monitor source patterns must stay inside each run")
        self.metrics = metrics or {}
        self.score_views = score_views or []
        for view in self.score_views:
            if (not isinstance(view, dict) or not isinstance(view.get('pattern'), str)
                    or Path(view['pattern']).is_absolute() or '..' in Path(view['pattern']).parts
                    or not isinstance(view.get('metric'), str)):
                raise ValueError('invalid configured score summary view')
        if not isinstance(self.metrics, dict) or any(not isinstance(v, dict) for v in self.metrics.values()):
            raise ValueError('metric display configuration must be an object')
        for options in self.metrics.values():
            if options.get('direction') not in {None, 'maximize', 'minimize'}:
                raise ValueError('metric direction must be explicit')
            bounds = options.get('range')
            if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2
                    or not all(_finite(v) for v in bounds) or bounds[0] >= bounds[1]):
                raise ValueError('metric range must contain increasing finite bounds')
        if not _finite(stale_s) or stale_s <= 0 or type(max_file_bytes) is not int or max_file_bytes < 1:
            raise ValueError('monitor observation limits must be positive')
        self.stale_s, self.max_bytes = stale_s, max_file_bytes
        self._cache = OrderedDict()
        self._steps = {}
        self._lock = threading.RLock()

    #: Child runs of a multi-layer run (``multivac_rsi.child_runs``), discovered to this depth.
    MAX_CHILD_DEPTH = 6
    #: Seconds a stack's step chart is reused; building it reads every ledger of the stack.
    STEPS_TTL_S = 20

    def runs(self):
        result = {}
        for index, root in enumerate(self.roots):
            for path in root.iterdir():
                self._discover(result, index, root, path, 0)
        return result

    def _discover(self, result, index, root, path, depth):
        if not path.is_dir() or path.is_symlink() or not path.resolve().is_relative_to(root):
            return
        if not any((path / f).is_file() for f in ("task_spec.json", "monitor_trajectory.jsonl")):
            return
        result[self._key(index, root, path)] = path
        if depth < self.MAX_CHILD_DEPTH and (path / "children").is_dir() and not (path / "children").is_symlink():
            for child in sorted((path / "children").glob("*/run")):
                if not child.parent.is_symlink():
                    self._discover(result, index, root, child, depth + 1)

    @staticmethod
    def _key(index, root, path):
        return hashlib.sha256((str(index) + ":" + path.relative_to(root).as_posix()).encode()).hexdigest()[:20]

    def name(self, run):
        """A run's display name: its path under the monitor root (child runs nest)."""
        run = Path(run)
        for root in self.roots:
            if run.is_relative_to(root):
                return run.relative_to(root).as_posix()
        return run.name

    def _parent(self, run):
        """``(parent name, depth)`` of a child run, else ``(None, None)``."""
        name = self.name(run)
        parts = name.split("/")
        depth = sum(1 for i in range(1, len(parts) - 1, 3) if parts[i] == "children")
        if len(parts) >= 4 and parts[-3] == "children" and parts[-1] == "run":
            return "/".join(parts[:-3]), depth
        return None, None

    def run(self, key):
        try:
            return self.runs()[key]
        except KeyError:
            raise FileNotFoundError("run not found") from None

    def stack_root(self, run):
        """The top run of the layer stack ``run`` belongs to; a single run is its own root."""
        while self._parent(run)[0] is not None:
            run = run.parents[2]  # <parent>/children/<id>/run
        return run

    def structure(self, key):
        """How the loop and the stack of the stack ``key`` belongs to changed (run_facts.structure)."""
        from multivac_rsi.run_facts import structure
        root = self.stack_root(self.run(key))
        return {**structure(root), "root": self.name(root)}

    def steps(self, key):
        """Step chart of the stack ``key`` belongs to: best score so far against the stack's tokens."""
        root = self.stack_root(self.run(key))
        now = time.monotonic()
        with self._lock:
            cached = self._steps.get(root)
            if cached and now - cached[0] < self.STEPS_TTL_S:
                return cached[1]
        chart = step_chart(root, metrics=self.metrics)
        options = self.metrics.get(chart.get("metric"), {})
        chart.update(root=self.name(root), unit=options.get("unit", "score"), range=options.get("range"))
        with self._lock:
            self._steps[root] = (now, chart)
        return chart

    def _safe(self, run, path):
        path = Path(path)
        if not path.resolve().is_relative_to(run.resolve()):
            raise ValueError("source escapes run")
        for parent in (path, *path.parents):
            if parent == run.parent:
                break
            if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)():
                raise ValueError("linked monitor source")
        return path

    def paths(self, run, category):
        result = set()
        for pattern in self.layout[category]:
            for path in run.glob(pattern):
                try:
                    if self._safe(run, path).is_file():
                        result.add(path)
                except ValueError:
                    continue
        return sorted(result)

    def read_json(self, run, path):
        try:
            path = self._safe(run, path)
            stat = path.stat()
            if stat.st_size > self.max_bytes:
                return {}, "source_too_large"
            key = (str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino)
            with self._lock:
                if key in self._cache:
                    return self._cache[key], None
            value = json.loads(path.read_bytes())
            if not isinstance(value, dict):
                return {}, "invalid_source"
            if not cacheable(stat):
                return value, None
            with self._lock:
                self._cache[key] = value
                while len(self._cache) > 512:
                    self._cache.popitem(last=False)
            return value, None
        except FileNotFoundError:
            return {}, "missing"
        except (OSError, ValueError):
            return {}, "unreadable_source"

    def lines(self, run, path, *, after=0, limit=100):
        """Byte-offset cursor; never advance over an incomplete live JSONL record."""
        path = self._safe(run, path)
        if type(after) is not int or after < 0 or not 1 <= limit <= 500:
            raise ValueError("invalid event page")
        if not path.is_file():
            return {"rows": [], "next": 0, "generation": None, "issues": ["missing"]}
        stat = path.stat()
        generation = f"{stat.st_dev}:{stat.st_ino}"
        rows, issues, scanned = [], [], 0
        with path.open("rb") as stream:
            if after > stat.st_size:
                raise ValueError("source truncated; restart cursor")
            if after:
                stream.seek(after - 1)
                if stream.read(1) != b"\n":
                    raise ValueError("cursor must be at a record boundary")
            stream.seek(after)
            while len(rows) < limit and scanned < self.max_bytes:
                start = stream.tell()
                line = stream.readline(min(self.max_bytes - scanned + 1, 1 << 20))
                if not line or not line.endswith(b"\n"):
                    stream.seek(start)
                    if len(line) >= (1 << 20):
                        issues.append("record_too_large")
                    break
                scanned += len(line)
                try:
                    body = json.loads(line)
                    if not isinstance(body, dict):
                        raise ValueError()
                    rows.append({"offset": start, "record": body})
                except ValueError:
                    issues.append(f"invalid_record:{start}")
            cursor = stream.tell()
        return {"rows": rows, "next": cursor, "generation": generation, "issues": issues}

    def recent(self, run, path, *, limit=100):
        """Bounded tail, preserving UTF-8 and byte-LF record boundaries."""
        try:
            path = self._safe(run, path)
            size = path.stat().st_size
            with path.open("rb") as stream:
                stream.seek(max(0, size - min(self.max_bytes, 512 << 10)))
                base = stream.tell()
                if base:
                    stream.readline()
                start = stream.tell()
                blob = stream.read(512 << 10)
            result = []
            offset = start
            for line in blob.split(b"\n")[:-1]:
                try:
                    body = json.loads(line)
                    if isinstance(body, dict):
                        result.append({"offset": offset, "record": body})
                except ValueError:
                    pass
                offset += len(line) + 1
            return result[-limit:]
        except (OSError, ValueError):
            return []

    def summary(self, key, run=None):
        run = run or self.run(key)
        task, _ = self.read_json(run, run / "task_spec.json")
        heartbeat, _ = self.read_json(run, run / "control/monitor_runtime.json")
        outcome, _ = self.read_json(run, run / "control/monitor_result.json")
        lineage, _ = (self.read_json(run, run / "control/self_iteration/lineage.json")
                      if (run / "control/self_iteration/lineage.json").is_file() else ({}, None))
        lineage = lineage if isinstance(lineage, dict) else {}
        promotion, _ = (self.read_json(run, run / "control/self_iteration/promotion.json")
                        if (run / "control/self_iteration/promotion.json").is_file() else ({}, None))
        for report_path in self.paths(run, 'reports'):
            reported, report_issue = self.read_json(run, report_path)
            if not report_issue and type(reported.get('ok')) is bool:
                outcome = reported
        native_report, _ = self.read_json(run, run / "agent_process/report.json")
        events = []
        for path in self.paths(run, "events"):
            for row in self.recent(run, path, limit=20):
                body = row["record"]
                events.append({"source": path.relative_to(run).as_posix(), "offset": row["offset"], **body})
        events.sort(key=lambda e: timestamp(e.get("ts")) or 0)
        last = events[-1] if events else {}
        age = max(0, time.time() - timestamp(heartbeat.get("observed_at"))) if timestamp(heartbeat.get("observed_at")) else None
        if outcome:
            status = "completed" if outcome.get("ok") is True else "failed"
        elif heartbeat.get("phase") == "finished":
            status = "completed" if heartbeat.get("ok") is True else "failed"
        elif age is not None and age <= self.stale_s:
            status = "running"
        else:
            status = "unknown"
        action_time = timestamp(last.get("ts"))
        action_age = max(0, time.time() - action_time) if action_time is not None else None
        if status == 'unknown' and action_age is not None and action_age <= self.stale_s:
            status = 'active'  # Observed action, not a claim that the process is alive.
        failure, _ = self.read_json(run, run / "control/runtime_failure.json")
        if failure and not heartbeat and not outcome:
            status = "failed"
        brokers = [self.read_json(run, p)[0] for p in self.paths(run, "broker")]
        usage = dict(read_usage(self, run))
        budget = task.get('budget') or {}
        usage['limits'] = {name: budget[name] for name in ('llm_tokens', 'gpu_s', 'wall_s',
            'lease_count', 'max_concurrent_gpus', 'max_concurrent_eval_gpus', 'max_concurrent_leases', 'max_gpu_per_lease', 'max_cpu_per_lease',
            'max_concurrent_weight_sets') if name in budget}
        cap = budget.get('llm_tokens')
        usage['remaining_tokens'] = (cap - usage['settled_tokens'] - usage['reserved_tokens']
            if type(cap) is int and usage['status'] == 'recorded' else None)
        resources = {r['lease_id']: dict(r) for r in usage['leases']}
        for path in self.paths(run, 'compute_requests'):
            envelope, issue = self.read_json(run, path)
            body = envelope.get('binding', {})
            payload = body.get('payload', {}) if isinstance(body, dict) else {}
            if not isinstance(payload, dict):
                continue
            lid = payload.get('lease_id')
            anchor = usage.get('compute_links', {}).get(lid)
            if issue or not anchor or envelope.get('sha256') != anchor:
                continue
            from multivac_rsi.operation_compute import encoded
            if hashlib.sha256(encoded(body)).hexdigest() != anchor or body.get('phase') != 'lease_request':
                continue
            spec = payload.get('spec', {})
            if not isinstance(spec, dict):
                continue
            row = resources.setdefault(lid, {'lease_id': lid, 'state': 'unknown'})
            row.update({'role': payload.get('role'), 'requested_gpu': spec.get('gpu'),
                'cpu': spec.get('cpu'), 'mem_gb': spec.get('mem_gb'),
                'request_source': path.relative_to(run).as_posix()})
        for row in heartbeat.get('resources', []):
            if isinstance(row, dict) and row.get('lease_id'):
                existing = resources.setdefault(row['lease_id'], {})
                recorded_state = existing.get('state')
                existing.update(row)
                if recorded_state in {'RELEASED', 'FAILED', 'TIMEOUT', 'KILLED', 'REJECTED'}:
                    existing['state'] = recorded_state
        usage.pop('compute_links', None)
        parent, depth = self._parent(run)
        return {"id": key, "name": self.name(run), "task": task.get("task_id", run.name),
                "parent_run_id": parent or (lineage.get("parent") or {}).get("run_id",
                                                                             task.get("extra", {}).get("parent_run_id")),
                "layer": depth if parent else lineage.get("depth", task.get("extra", {}).get("rsi_depth")),
                "self_iteration": {"subject": lineage.get("subject"),
                                   "generation": (lineage.get("generation") or {}).get("index"),
                                   "promoted": promotion.get("promoted") if isinstance(promotion, dict) else None}
                                  if lineage else None,
                "status": status, "heartbeat_age_s": age,
                "activity_age_s": action_age,
                "observed_at": heartbeat.get("observed_at"), "controller_pid": heartbeat.get("pid"),
                "agent_status": ("completed" if native_report.get("ok") else "failed") if native_report else "unknown",
                "latest_action": last.get("event", last.get("op")), "latest_action_at": last.get("ts"),
                "completed_attempts": sum(len(b.get("history", [])) for b in brokers),
                "selected_attempt": next((b.get("selected_attempt_id") for b in brokers if b.get("selected_attempt_id")), None),
                "resources": list(resources.values()), "phase": heartbeat.get("phase"),
                "usage": usage,
                "observation_error": heartbeat.get("observation_error"),
                "report": outcome, "recent_events": events[-25:],
                "historical": not bool(heartbeat), "score_series": self.scores(run, brokers)}

    def scores(self, run, brokers=None):
        brokers = brokers if brokers is not None else [self.read_json(run, p)[0] for p in self.paths(run, "broker")]
        order, references, identities = {}, {}, {}
        for broker in brokers:
            order.update({str(r["attempt_id"]): i + 1 for i, r in enumerate(broker.get("history", []))})
            identities.update({r['payload_sha256']: str(r['attempt_id']) for r in broker.get('history', []) if r.get('payload_sha256')})
            references.update({str(r.get("attempt_id")): str(rid) for rid, r in broker.get("references", {}).items()
                               if isinstance(r, dict)})
        # A run may bind several references (a no-harness control arm beside the compared
        # harness); each is a measured baseline, but only the evaluation's own
        # ``baseline.reference_id`` is what candidates are compared with.
        task, _ = self.read_json(run, run / "task_spec.json")
        extra = task.get("extra") if isinstance(task, dict) and isinstance(task.get("extra"), dict) else {}
        intent = extra.get("run_intent") if isinstance(extra.get("run_intent"), dict) else {}
        evaluation = intent.get("evaluation") if isinstance(intent.get("evaluation"), dict) else {}
        declared = evaluation.get("baseline") if isinstance(evaluation.get("baseline"), dict) else {}
        compared = declared.get("reference_id") if isinstance(declared.get("reference_id"), str) else None
        groups = {}
        for path in self.paths(run, "receipts"):
            raw, issue = self.read_json(run, path)
            if issue or not isinstance(raw.get("metrics"), dict):
                continue
            rel = path.relative_to(run).as_posix()
            aid = path.parent.name
            aid = identities.get(raw.get('model_fingerprint'), aid) if aid not in order else aid
            meta = raw.get("metadata") or {}
            if not isinstance(meta, dict):
                meta = {}
            baseline = aid in references or meta.get("purpose") in {"reference", "baseline"}
            if not baseline and aid not in order:
                # Formal adapters use explicit baseline/selected directories.
                baseline = "baseline" in path.relative_to(run).parts
            reference_id = references.get(aid) or (meta.get("reference_id") if baseline else None)
            reference_id = reference_id if isinstance(reference_id, str) else None
            comparison = baseline and (compared is None or reference_id in (None, compared))
            phase = "formal" if "formal_host" in path.relative_to(run).parts else str(meta.get("phase", "research"))
            fp = raw.get("evaluator_fingerprint")
            for metric, value in raw["metrics"].items():
                if not _finite(value):
                    continue
                # A present-but-empty split means no split was declared, which is
                # what 'unspecified' is for; `.get(key, default)` would keep the ''
                # and make the series read as comparable.
                split = str(meta.get('split') or self.metrics.get(metric, {}).get('split') or 'unspecified')
                identity = json.dumps([raw.get("adapter"), fp, split, phase, metric], ensure_ascii=False)
                series = groups.setdefault(identity, {"id": hashlib.sha256(identity.encode()).hexdigest()[:16],
                    "metric": metric, "evaluator": fp, "split": split, "phase": phase,
                    "direction": self.metrics.get(metric, {}).get("direction"),
                    "range": self.metrics.get(metric, {}).get("range"),
                    "unit": self.metrics.get(metric, {}).get("unit", "score"), "points": []})
                series["points"].append({"attempt_id": aid, "round": 0 if baseline else order.get(aid),
                    "baseline": baseline, "reference_id": reference_id, "comparison": comparison,
                    "value": value, "samples": meta.get("samples"),
                    "selected": any(b.get("selected_attempt_id") == aid for b in brokers),
                    "candidate": raw.get("model_fingerprint"), "source": rel,
                    "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "observed_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()})
        # Some evaluators publish a baseline/selected scalar summary instead of
        # two EvaluationReceipts. Its schema is selected by configuration.
        for view in self.score_views:
            for path in run.glob(view['pattern']):
                raw, issue = self.read_json(run, path)
                if issue or raw.get('ok') is not True:
                    continue
                proof, proof_issue = self.read_json(run, run / view.get('evaluator_source', '__missing__'))
                if proof_issue:
                    continue
                metric = view['metric']; aid = raw.get(view.get('candidate_id_field', 'attempt_id'))
                candidate = raw.get(view.get('candidate_field', 'score'))
                if not _finite(candidate) or proof.get('metrics', {}).get(metric) != candidate:
                    continue
                if raw.get('candidate_sha256') != proof.get('model_fingerprint'):
                    continue
                fp = proof.get('evaluator_fingerprint')
                split = str(view.get('split') or self.metrics.get(metric, {}).get('split') or 'unspecified')
                phase = view.get('phase', 'final')
                identity = json.dumps([proof.get('adapter'), fp, split, phase, metric], ensure_ascii=False)
                series = groups.setdefault(identity, {'id': hashlib.sha256(identity.encode()).hexdigest()[:16],
                    'metric': metric, 'evaluator': fp, 'split': split, 'phase': phase,
                    'direction': self.metrics.get(metric, {}).get('direction'),
                    'range': self.metrics.get(metric, {}).get('range'),
                    'unit': self.metrics.get(metric, {}).get('unit', 'score'), 'points': []})
                for baseline, value in ((True, raw.get(view.get('baseline_field', 'baseline_score'))), (False, candidate)):
                    if not _finite(value) or any(p['baseline'] == baseline and p['attempt_id'] == ('reference' if baseline else aid) for p in series['points']):
                        continue
                    series['points'].append({'attempt_id': 'reference' if baseline else aid,
                        'round': 0 if baseline else order.get(aid), 'baseline': baseline, 'value': value,
                        'samples': raw.get('samples'), 'selected': not baseline,
                        'candidate': None if baseline else raw.get('candidate_sha256'),
                        'source': path.relative_to(run).as_posix(), 'receipt_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'observed_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()})
        for series in groups.values():
            series["points"].sort(key=lambda p: (p["round"] is None, p["round"] or 0, p["source"]))
            series["comparable"] = bool(series["evaluator"] and series["split"] != "unspecified")
        return list(groups.values())

    def sources(self, key):
        run = self.run(key)
        result = []
        for category in ("events", "native", "archives"):
            for path in self.paths(run, category):
                rel = path.relative_to(run).as_posix()
                result.append({"id": hashlib.sha256(rel.encode()).hexdigest()[:20], "path": rel,
                    "kind": category, "size": path.stat().st_size,
                    "content": "projected" if category == "events" else "as_recorded"})
        return result

    def source(self, key, source_id):
        run = self.run(key)
        info = next((s for s in self.sources(key) if s["id"] == source_id), None)
        if info is None:
            raise FileNotFoundError("trace source not found")
        return run, self._safe(run, run / info["path"]), info

    def archive(self, key, source_id, *, member=None, after=0, limit=100):
        run, path, info = self.source(key, source_id)
        if info["kind"] != "archives":
            raise ValueError("not a native archive")
        with tarfile.open(path, "r:gz") as archive:
            members, total = [], 0
            for entry in archive:
                total += entry.size
                if len(members) >= 100 or not entry.isfile() or total > 64 << 20:
                    raise ValueError("invalid trace archive")
                members.append(entry)
            if len({m.name for m in members}) != len(members):
                raise ValueError("duplicate trace member")
            manifest_entry = archive.getmember("manifest.json")
            if manifest_entry.size > 512 << 10:
                raise ValueError("trace manifest too large")
            manifest = json.load(archive.extractfile(manifest_entry))
            content = "sanitized" if manifest.get("sanitized") is True else "original" if manifest.get("sanitized") is False else "unspecified"
            names = [m.name for m in members if m.name.endswith(".jsonl")]
            if member is None:
                return {"members": names, "content": content, "manifest": manifest}
            if member not in names or type(after) is not int or after < 0 or not 1 <= limit <= 500:
                raise ValueError("invalid native trace page")
            entry = archive.getmember(member)
            blob = archive.extractfile(entry).read()
            expected = next((f for f in manifest.get("files", []) if f.get("path") == member), {})
            if hashlib.sha256(blob).hexdigest() != expected.get("sha256"):
                raise ValueError("trace member integrity mismatch")
            rows = []
            for index, line in enumerate(blob.split(b"\n")):
                if index < after:
                    continue
                if line.strip():
                    rows.append({"offset": index, "record": json.loads(line)})
                if len(rows) >= limit:
                    break
            return {"rows": rows, "next": rows[-1]["offset"] + 1 if rows else after, "content": content}
