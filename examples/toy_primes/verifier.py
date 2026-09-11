"""Toy inner verifier. Runs inside an ENV lease.

usage: python verifier.py --candidate <file.py> --items <items.json> --out <scores.json>

The candidate must define ``solve(n) -> int`` returning the number of primes <= n.
Score per item: 1.0 if exact, else 1 / (1 + relative error).
"""

import argparse
import importlib.util
import json
import math


def prime_count(n: int) -> int:
    if n < 2:
        return 0
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(math.isqrt(n)) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    return sum(sieve)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("cand", a.candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    items = json.load(open(a.items, encoding="utf-8"))
    scores = {}
    for n in items:
        truth = prime_count(n)
        try:
            got = int(mod.solve(n))
            scores[str(n)] = 1.0 if got == truth else 1.0 / (1.0 + abs(got - truth) / max(truth, 1))
        except Exception:
            scores[str(n)] = 0.0
    json.dump({"items": scores}, open(a.out, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
