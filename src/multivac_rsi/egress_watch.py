"""Driver-only egress for an evaluated session: advisory routing plus detection.

An evaluated session (a harness scored by sessions on the run's Driver) has to
reach the metered Driver proxy on the control host, and the scheduler offers a
unit either no network or all of it: there is no allow-list mode. So the
``env`` lease these sessions run in is ``network: open``, and the session's
code can reach anything.

**What can be enforced here, and what cannot.** Inside the unit there is no
``CAP_NET_ADMIN`` and no user namespace:

* a private network namespace with only a route to the proxy needs its
  loopback brought up, or a veth pair, and both need ``CAP_NET_ADMIN``; a
  namespace without them has no TCP at all, and the harness's HTTP client
  speaks TCP, not a Unix socket;
* filtering ``connect`` by destination with seccomp cannot read the address
  (seccomp sees the pointer, not the bytes); a user-notification supervisor
  can, but its allow-and-continue answer is documented as racy against a
  second thread rewriting the address, and ``io_uring`` and ``sendto``/
  ``sendmsg`` addresses need the same treatment;
* Landlock restricts TCP ``connect`` by port only from ABI 4, and the units
  here run ABI 1.

So ``driver_only`` is **advisory**: :func:`advisory_environment` points every
proxy variable at a closed local port and exempts only the Driver's host, so a
client that honours the standard variables fails fast for anything but the
Driver. A client that opens its own sockets is not stopped. What makes it
checkable is **detection**: :func:`main` runs the session's command and samples
the unit's ``/proc/net/{tcp,tcp6,udp,udp6}`` while it runs, recording every
outbound remote endpoint that is not the Driver proxy or loopback. A sample
misses a connection opened and fully torn down between two samples (a TCP
connection the client closes lingers in ``TIME_WAIT`` for a minute and is
seen), so the count is a lower bound: zero means none was seen, never that
none happened. The caller decides what a non-zero count does
(``egress_violation``: ``record`` or ``fail``).
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

SCHEMA = "multivac_rsi.egress_watch.v1"
#: The discard port: nothing listens on it in a unit, so a proxied request is refused at once.
CLOSED_PROXY = "http://127.0.0.1:9"
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
#: Kernel TCP states, ``include/net/tcp_states.h``.
TCP_STATES = {"01": "ESTABLISHED", "02": "SYN_SENT", "03": "SYN_RECV", "04": "FIN_WAIT1", "05": "FIN_WAIT2",
              "06": "TIME_WAIT", "07": "CLOSE", "08": "CLOSE_WAIT", "09": "LAST_ACK", "0A": "LISTEN",
              "0B": "CLOSING"}
TABLES = (("tcp", 4), ("tcp6", 6), ("udp", 4), ("udp6", 6))
#: At most this many distinct endpoints are listed; the count is always complete.
MAX_LISTED = 200


def advisory_environment(driver_host: str) -> dict[str, str]:
    """Proxy variables that send every honouring client nowhere except to ``driver_host``."""
    host = str(driver_host).strip("[]")
    if not host:
        raise ValueError("driver-only egress needs the Driver proxy host")
    exempt = "localhost,127.0.0.1,::1," + host
    return {**{name: CLOSED_PROXY for name in PROXY_VARIABLES}, "NO_PROXY": exempt, "no_proxy": exempt}


def _address(hex_address: str, family: int) -> tuple[str, int]:
    ip_hex, port_hex = hex_address.split(":")
    raw = bytes.fromhex(ip_hex)
    # /proc/net prints each 32-bit word in host (little-endian) byte order.
    raw = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
    ip = ipaddress.ip_address(raw if family == 6 else raw[:4])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip), int(port_hex, 16)


def parse_table(text: str, *, proto: str, family: int) -> list[dict]:
    """The sockets of one ``/proc/net`` table: local and remote endpoint and state."""
    rows = []
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4:
            continue
        local, remote = _address(fields[1], family), _address(fields[2], family)
        state = TCP_STATES.get(fields[3].upper(), fields[3]) if proto.startswith("tcp") else fields[3]
        rows.append({"proto": proto, "local": local, "remote": remote, "state": state})
    return rows


def _unspecified(ip: str) -> bool:
    return ipaddress.ip_address(ip).is_unspecified


def outbound_violations(rows: list[dict], allowed: set[tuple[str, int]]) -> list[dict]:
    """Rows that are outbound connections to anything but an allowed endpoint or loopback.

    Inbound connections (the scheduler's own shell into the unit) arrive on a
    local port some socket listens on, and are not egress.
    """
    listening = {row["local"][1] for row in rows
                 if row["proto"].startswith("tcp") and row["state"] == "LISTEN"}
    found = []
    for row in rows:
        ip, port = row["remote"]
        if _unspecified(ip) or port == 0:
            continue  # listening, or an unconnected UDP socket
        if ipaddress.ip_address(ip).is_loopback or (ip, port) in allowed:
            continue
        if row["proto"].startswith("tcp") and row["local"][1] in listening:
            continue
        found.append(row)
    return found


def resolve_allowed(endpoints) -> set[tuple[str, int]]:
    """``host:port`` strings as the address pairs a socket table shows."""
    allowed = set()
    for endpoint in endpoints:
        host, _, port = str(endpoint).rpartition(":")
        host = host.strip("[]")
        if not host or not port.isdigit():
            raise ValueError("allowed endpoints are host:port")
        for info in socket.getaddrinfo(host, int(port), proto=socket.IPPROTO_TCP):
            ip = ipaddress.ip_address(info[4][0])
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            allowed.add((str(ip), int(port)))
    return allowed


class Watch:
    """Accumulates distinct non-allowed outbound endpoints over samples."""

    def __init__(self, allowed: set[tuple[str, int]], proc_net: Path = Path("/proc/net")):
        self.allowed, self.proc_net = allowed, Path(proc_net)
        self.started, self.samples, self.unreadable = time.monotonic(), 0, set()
        self.endpoints: dict[tuple, dict] = {}

    def sample(self) -> None:
        rows = []
        for name, family in TABLES:
            try:
                rows += parse_table((self.proc_net / name).read_text(encoding="ascii"), proto=name, family=family)
            except OSError:
                self.unreadable.add(name)
        self.samples += 1
        for row in outbound_violations(rows, self.allowed):
            key = (row["proto"].rstrip("6"), row["remote"])
            if key not in self.endpoints:
                self.endpoints[key] = {"proto": key[0], "remote": "%s:%d" % row["remote"], "state": row["state"],
                                       "first_seen_s": round(time.monotonic() - self.started, 3)}

    def report(self, *, interval_s: float, exit_code: int | None) -> dict:
        listed = sorted(self.endpoints.values(), key=lambda item: item["first_seen_s"])
        return {"schema": SCHEMA, "enforcement": "advisory", "detection": "sampled /proc/net socket tables",
                "allowed": sorted("%s:%d" % pair for pair in self.allowed), "interval_s": interval_s,
                "samples": self.samples, "unreadable_tables": sorted(self.unreadable),
                "non_driver_endpoints": len(listed), "endpoints": listed[:MAX_LISTED],
                "command_exit_code": exit_code}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a command and record its unit's non-Driver egress")
    parser.add_argument("--allow", action="append", default=[], metavar="HOST:PORT")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0 < args.interval <= 60:
        parser.error("a command after -- and an interval in (0, 60] are required")
    watch = Watch(resolve_allowed(args.allow))
    child = subprocess.Popen(command)

    def forward(signum, _frame):
        if child.poll() is None:
            child.send_signal(signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    code = None
    try:
        while code is None:
            watch.sample()
            try:
                code = child.wait(timeout=args.interval)
            except subprocess.TimeoutExpired:
                continue
        watch.sample()
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_name(args.out.name + ".tmp")
        temporary.write_text(json.dumps(watch.report(interval_s=args.interval, exit_code=code), indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, args.out)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
