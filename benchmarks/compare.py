"""Fail on search divergence before printing any speedup."""
import json
import math
from pathlib import Path
import sys


def compare(before, after, path=()):
    if type(before) is not type(after):
        raise AssertionError((path, type(before), type(after)))
    if isinstance(before, dict):
        if before.keys() != after.keys():
            raise AssertionError((path, before.keys() ^ after.keys()))
        for key in before:
            compare(before[key], after[key], path + (key,))
    elif isinstance(before, list):
        if len(before) != len(after):
            raise AssertionError((path, len(before), len(after)))
        for i, (a, b) in enumerate(zip(before, after)):
            compare(a, b, path + (i,))
    elif isinstance(before, float) and any(k in path for k in ("geometry", "trajectory", "inputs")):
        if not math.isclose(before, after, rel_tol=0, abs_tol=1e-10):
            raise AssertionError((path, before, after))
    elif before != after:
        raise AssertionError((path, before, after))


def main(reference, candidate):
    old, new = [json.loads(Path(p).read_text()) for p in (reference, candidate)]
    if "rollout_seconds" not in old:
        compare(old, new)
        print("Trace parity passed", len(old["rollouts"]), "rollouts")
        return
    times = ("setup_seconds", "total_seconds", "rollout_seconds")
    compare(*[{k: v for k, v in run.items() if k not in times} for run in (old, new)])
    for run in (old, new):
        if run["status"] == "timeout" or len(run["rollout_seconds"]) != len(run["steps"]):
            raise ValueError("Incomplete benchmark")
    for label, fn in [
        ("total", lambda r: r["total_seconds"]),
        ("first", lambda r: r["rollout_seconds"][0]),
        ("remaining", lambda r: sum(r["rollout_seconds"][1:])),
    ]:
        a, b = fn(old), fn(new)
        if b:
            print(f"{old['scenario']} {label} {a:.3f}s -> {b:.3f}s, {a/b:.2f}x, {(1-b/a)*100:.1f}% less time")


if __name__ == "__main__":
    main(*sys.argv[1:])
