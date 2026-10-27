"""Score one LUT-6 mapping of an EPFL circuit.

Usage: python3 score.py <instance_dir> <mapped.blif>
Prints one JSON line {"feasible": bool, "objective": LUT count|null, "levels": n, ...}.
The BLIF must be combinational (only .model/.inputs/.outputs/.names/.end),
every .names node has at most 6 inputs, and ABC's combinational equivalence
check against the instance's circuit.aig must report equivalence. LUTs are
.names nodes with at least two inputs: constants, buffers and inverters are
free, as in the published LUT-6 counts where complemented edges cost nothing.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

MAX_FANIN = 6
ABC = os.environ.get("RSI_ABC", "yosys-abc")


class BlifError(ValueError):
    pass


def logical_lines(text):
    pending = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        line, pending = (pending + line).strip(), ""
        if line:
            yield line


def parse_blif(text):
    """Inputs, outputs and {output: fanins} of a single-model combinational BLIF."""
    inputs, outputs, nodes, models = [], [], {}, 0
    for line in logical_lines(text):
        if not line.startswith("."):
            continue  # cube lines of the current .names
        tokens = line.split()
        keyword = tokens[0]
        if keyword == ".model":
            models += 1
        elif keyword == ".inputs":
            inputs += tokens[1:]
        elif keyword == ".outputs":
            outputs += tokens[1:]
        elif keyword == ".names":
            if len(tokens) < 2:
                raise BlifError(".names without an output")
            if tokens[-1] in nodes or tokens[-1] in inputs:
                raise BlifError("signal driven twice: " + tokens[-1])
            nodes[tokens[-1]] = tokens[1:-1]
        elif keyword == ".end":
            break
        else:
            raise BlifError("unsupported BLIF construct " + keyword)
    if models != 1:
        raise BlifError("expected exactly one .model")
    return inputs, outputs, nodes


def lut_count(nodes):
    return sum(1 for fanins in nodes.values() if len(fanins) > 1)


def levels(inputs, outputs, nodes):
    depth = {name: 0 for name in inputs}
    for start in nodes:
        if start in depth:
            continue
        # Iterative depth-first search; ``visiting`` holds the open path.
        stack, visiting = [(start, iter(nodes[start]))], {start}
        while stack:
            name, fanins = stack[-1]
            child = next((f for f in fanins if f not in depth), None)
            if child is None:
                stack.pop()
                visiting.discard(name)
                depth[name] = (max(depth[f] for f in nodes[name]) + 1) if nodes[name] else 0
            elif child in visiting:
                raise BlifError("combinational loop through " + child)
            elif child not in nodes:
                raise BlifError("undriven signal " + child)
            else:
                visiting.add(child)
                stack.append((child, iter(nodes[child])))
    missing = [name for name in outputs if name not in depth]
    if missing:
        raise BlifError("undriven output " + missing[0])
    return max((depth[name] for name in outputs), default=0)


def equivalent(aig, blif):
    work = tempfile.mkdtemp(prefix="cec-")
    try:
        # Copy both into plain names so no path reaches ABC's command parser.
        shutil.copyfile(aig, os.path.join(work, "golden.aig"))
        shutil.copyfile(blif, os.path.join(work, "mapped.blif"))
        run = subprocess.run([ABC, "-c", "cec golden.aig mapped.blif"], cwd=work, capture_output=True, text=True)
        return run.returncode == 0 and "Networks are equivalent" in run.stdout, run.stdout[-500:]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def score(instance_dir, mapped):
    if not os.path.isfile(mapped):
        return {"feasible": False, "objective": None, "reason": "no_output"}
    try:
        with open(mapped, encoding="utf-8", errors="strict") as handle:
            inputs, outputs, nodes = parse_blif(handle.read())
        wide = max((len(fanins) for fanins in nodes.values()), default=0)
        if wide > MAX_FANIN:
            return {"feasible": False, "objective": None, "reason": "fanin_" + str(wide)}
        depth = levels(inputs, outputs, nodes)
    except (BlifError, UnicodeDecodeError) as error:
        return {"feasible": False, "objective": None, "reason": "blif: " + str(error)[:200]}
    ok, log = equivalent(os.path.join(instance_dir, "circuit.aig"), mapped)
    luts = lut_count(nodes)
    if not ok:
        return {"feasible": False, "objective": None, "reason": "not_equivalent", "abc": log}
    return {"feasible": True, "objective": luts, "levels": depth}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <mapped.blif>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
