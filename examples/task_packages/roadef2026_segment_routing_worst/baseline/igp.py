"""Baseline for ROADEF/EURO 2026 T-Adaptive Segment Routing: plain IGP routing.

Usage: python3 igp.py <net.json> <tm.json> <scenario.json> <srpaths.json>

Writes no segment-routing path, so every demand follows the network's own
shortest paths in every time slot; this spends none of the change budget.
"""
import json
import sys


def main(argv):
    if len(argv) != 5:
        raise SystemExit("usage: igp.py <net.json> <tm.json> <scenario.json> <srpaths.json>")
    with open(argv[1], encoding="utf-8") as handle:
        network = json.load(handle)
    with open(argv[2], encoding="utf-8") as handle:
        traffic = json.load(handle)
    with open(argv[3], encoding="utf-8") as handle:
        scenario = json.load(handle)
    print("nodes", len(network["nodes"]), "links", len(network["links"]), "demands", len(traffic["demands"]),
          "slots", traffic["num_time_slots"], "max_segments", scenario["max_segments"], file=sys.stderr)
    with open(argv[4], "w", encoding="utf-8") as handle:
        json.dump({"srpaths": []}, handle)


if __name__ == "__main__":
    main(sys.argv)
