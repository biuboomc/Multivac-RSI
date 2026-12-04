"""Loopback-only read-only Monitor API and static UI, using only the stdlib."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import threading
import time

from multivac_rsi.monitoring.store import RunStore

DEFAULT_PORT = 8766


class MonitorIndex:
    """Build historical projections off the HTTP path; refresh only changed runs."""
    def __init__(self, store):
        self.store, self.rows, self.signatures = store, {}, {}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.rows = {key: {"id": key, "name": store.name(run), "status": "unknown", "indexing": True}
                     for key, run in store.runs().items()}
        self.thread = threading.Thread(target=self.loop, daemon=True, name="monitor-index")
        self.thread.start()

    def loop(self):
        while not self.stop.is_set():
            try:
                runs = self.store.runs()
                with self.lock:
                    self.rows = {key: self.rows.get(key, {"id": key, "name": self.store.name(run),
                        "status": "unknown", "indexing": True}) for key, run in runs.items()}
                for key, run in runs.items():
                    if self.stop.is_set():
                        break
                    signature = []
                    for name in ("monitor_trajectory.jsonl", "gate_audit.jsonl", "control/monitor_runtime.json",
                                 "control/monitor_result.json", "heval/broker_state.json", "ledger.jsonl", "task_spec.json"):
                        try:
                            stat = (run / name).stat()
                            signature.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
                        except OSError:
                            signature.append(None)
                    if signature[2] is not None:
                        signature.append(int(time.time() / 10))
                    elif self.rows.get(key, {}).get('status') == 'active':
                        signature.append(int(time.time() / 10))
                    if self.signatures.get(key) == signature:
                        continue
                    try:
                        summary = self.store.summary(key, run)
                    except (ValueError, OSError, TypeError, KeyError) as error:
                        summary = {"id": key, "name": self.store.name(run), "status": "unknown",
                                   "observation_error": type(error).__name__}
                    with self.lock:
                        self.rows[key] = summary
                        self.signatures[key] = signature
            except OSError:
                pass
            self.stop.wait(3)

    def snapshot(self):
        with self.lock:
            return list(self.rows.values())


def create_server(store, *, port=DEFAULT_PORT, host="127.0.0.1"):
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Monitor binds loopback only; use an SSH tunnel for remote access")
    static = Path(__file__).parent / "static"
    index = MonitorIndex(store)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Paths and query values may identify private research.

        def send(self, value, *, status=200, content_type="application/json; charset=utf-8"):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            # Reject cross-origin websites reading a private loopback service.
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self.send({"error": "cross_origin_denied"}, status=403)
            if urlsplit('http://' + self.headers.get('Host', '')).hostname not in {'127.0.0.1', 'localhost'}:
                return self.send({"error": "host_denied"}, status=403)
            path = urlsplit(self.path)
            query = parse_qs(path.query)
            parts = path.path.strip("/").split("/")
            try:
                if path.path in {"/", "/app.js", "/app.css"}:
                    file = {"/": "index.html", "/app.js": "app.js", "/app.css": "app.css"}[path.path]
                    kind = {"index.html": "text/html", "app.js": "text/javascript", "app.css": "text/css"}[file]
                    return self.send((static / file).read_bytes(), content_type=kind + "; charset=utf-8")
                if parts == ["api", "runs"]:
                    return self.send({"schema_version": "multivac_rsi.monitor.api.v1", "runs": index.snapshot()})
                if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                    key = parts[2]
                    if len(parts) == 3:
                        return self.send(store.summary(key))
                    if parts[3:] == ["sources"]:
                        return self.send({"sources": store.sources(key)})
                    if parts[3:] == ["steps"]:
                        return self.send(store.steps(key))
                    if parts[3:] == ["structure"]:
                        return self.send(store.structure(key))
                    if len(parts) == 5 and parts[3] == "sources":
                        run, source, info = store.source(key, parts[4])
                        after, limit = int(query.get("after", ["0"])[0]), int(query.get("limit", ["100"])[0])
                        if info["kind"] == "archives":
                            return self.send(store.archive(key, parts[4], member=query.get("member", [None])[0], after=after, limit=limit))
                        page = store.lines(run, source, after=after, limit=limit)
                        expected = query.get("generation", [None])[0]
                        if expected is not None and expected != page["generation"]:
                            return self.send({"error": "source_rotated", "restart": True}, status=409)
                        return self.send({**page, "content": info["content"]})
                return self.send({"error": "not_found"}, status=404)
            except FileNotFoundError:
                return self.send({"error": "not_found"}, status=404)
            except (ValueError, TypeError, KeyError):
                return self.send({"error": "invalid_request_or_source"}, status=400)
            except OSError:
                return self.send({"error": "observation_unavailable"}, status=503)

    class Server(ThreadingHTTPServer):
        def server_close(self):
            index.stop.set()
            index.thread.join(timeout=1)
            super().server_close()
    try:
        return Server((host, port), Handler)
    except BaseException:
        index.stop.set()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only RSI Monitor")
    parser.add_argument("--runs-root", action="append", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if set(config) - {"roots", "layout", "metrics", "score_views", "stale_s", "max_file_bytes"}:
        parser.error("unknown Monitor configuration option")
    roots = args.runs_root or config.pop("roots", None)
    config.pop("roots", None)
    if not roots:
        parser.error("provide --runs-root or config roots")
    store = RunStore(roots, **config)
    server = create_server(store, port=args.port)
    print(f"RSI Monitor http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
