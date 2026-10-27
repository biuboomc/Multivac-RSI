"""Greedy baseline for the ROADEF/EURO 2020 RTE maintenance planning problem.

Usage: python3 greedy.py <instance.json> <solution.txt> <time_limit_s>

Interventions are placed one at a time at the start with the lowest mean risk
that keeps every resource upper bound and exclusion; while time remains each
intervention is moved to a cheaper start that still fits. The quantile
(expected excess) part of the objective and resource lower bounds are ignored.
"""
import json
import sys
import time

TOLERANCE = 1e-6


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def start_options(intervention, horizon, scenarios):
    """(mean risk, start, duration, [(resource, time index, workload)]) per admissible start, cheapest first."""
    options = []
    for start in range(1, int(intervention["tmax"]) + 1):
        duration = int(intervention["Delta"][start - 1])
        if start + duration - 1 > horizon:
            continue
        risk = 0.0
        for t in range(start, start + duration):
            values = intervention["risk"].get(str(t), {}).get(str(start))
            if values:
                risk += sum(values) / scenarios[t - 1]
        work = []
        for resource, by_time in intervention["workload"].items():
            for t in range(start, start + duration):
                value = by_time.get(str(t), {}).get(str(start))
                if value:
                    work.append((resource, t - 1, float(value)))
        options.append((risk, start, duration, work))
    options.sort(key=lambda option: (option[0], option[1]))
    return options


class Schedule:
    def __init__(self, instance):
        self.horizon = int(instance["T"])
        self.upper = {name: [float(v) for v in resource["max"]] for name, resource in instance["Resources"].items()}
        self.usage = {name: [0.0] * self.horizon for name in self.upper}
        seasons = {name: {int(t) for t in times} for name, times in instance["Seasons"].items()}
        self.exclusions = {}
        for first, second, season in instance["Exclusions"].values():
            self.exclusions.setdefault(first, []).append((second, seasons[season]))
            self.exclusions.setdefault(second, []).append((first, seasons[season]))
        self.chosen = {}

    def overflow(self, name, option):
        _, start, duration, work = option
        excess = sum(max(0.0, self.usage[r][t] + v - self.upper[r][t]) for r, t, v in work)
        for other, times in self.exclusions.get(name, ()):
            if other in self.chosen:
                _, other_start, other_duration, _ = self.chosen[other]
                excess += sum(1.0 for t in times if start <= t < start + duration
                              and other_start <= t < other_start + other_duration)
        return excess

    def fits(self, name, option):
        return self.overflow(name, option) <= TOLERANCE

    def place(self, name, option, sign=1.0):
        for resource, t, value in option[3]:
            self.usage[resource][t] += sign * value
        if sign > 0:
            self.chosen[name] = option
        else:
            del self.chosen[name]


def solve(instance, deadline):
    scenarios = [int(n) for n in instance["Scenarios_number"]]
    options = {name: start_options(item, int(instance["T"]), scenarios)
               for name, item in instance["Interventions"].items()}
    schedule = Schedule(instance)
    # Hardest first: few admissible starts, then heavy workload.
    order = sorted(options, key=lambda name: (len(options[name]),
                                              -max((sum(v for _, _, v in o[3]) for o in options[name]), default=0.0)))
    for name in order:
        fitting = next((option for option in options[name] if schedule.fits(name, option)), None)
        if fitting is None:
            fitting = min(options[name], key=lambda option: (schedule.overflow(name, option), option[0]))
        schedule.place(name, fitting)
    improved = True
    while improved and time.monotonic() < deadline:
        improved = False
        for name in order:
            if time.monotonic() >= deadline:
                break
            current = schedule.chosen[name]
            schedule.place(name, current, sign=-1.0)
            if schedule.fits(name, current):
                # A fitting intervention moves only to a strictly cheaper fitting start.
                pick = next((option for option in options[name] if option[0] < current[0] - TOLERANCE
                             and schedule.fits(name, option)), current)
            else:
                pick = next((option for option in options[name] if schedule.fits(name, option)), current)
            schedule.place(name, pick)
            improved = improved or pick is not current
    return {name: option[1] for name, option in schedule.chosen.items()}


def main(argv):
    if len(argv) != 4:
        raise SystemExit("usage: greedy.py <instance.json> <solution.txt> <time_limit_s>")
    deadline = time.monotonic() + 0.8 * float(argv[3])
    starts = solve(load(argv[1]), deadline)
    with open(argv[2], "w", encoding="utf-8") as handle:
        for name in sorted(starts):
            handle.write(name + " " + str(starts[name]) + "\n")


if __name__ == "__main__":
    main(sys.argv)
