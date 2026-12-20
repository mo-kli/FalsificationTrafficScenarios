"""Compare installed native reach kernels in isolated Python processes."""

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys


def original(source, control, target, dt, backward):
    if backward:
        prop = source.copy().minkowski_sum(control)
        prop.linear_reach(-dt)
        prop.convex_hull()
        target.remove_duplicates_start_end(1e-6)
        prop.remove_duplicates_start_end(1e-6)
    else:
        def forward():
            state = source.copy()
            state.linear_reach(dt)
            return state.minkowski_sum(control)

        # The old Python path discarded the first result and propagated again.
        forward().remove_duplicates_start_end(1e-6)
        target.remove_duplicates_start_end(1e-6)
        prop = forward()
        prop.convex_hull()
    return target.intersect_polyhedron(prop)


def cases(native, kernel):
    rng = random.Random(427)
    polygon = native.Polyhedron2VRep
    for i in range(500):
        dt = rng.choice([0.05, 0.1, 0.3, 0.5])
        x, v = rng.uniform(-100, 100), rng.uniform(0, 40)
        w = rng.uniform(0.1, 8) if i % 5 else 1e-8
        h = rng.uniform(0.1, 4) if i % 7 else 1e-7
        n = rng.randrange(3, 13)
        angles = [2 * math.pi * j / n for j in range(n)]
        points = [[x + w * math.cos(a), v + h * math.sin(a)] for a in angles]
        if i % 2:
            points.reverse()
        if i % 11 == 0:
            points.append(points[0])
        for backward in (False, True):
            sign = -1 if backward else 1
            source = polygon(points)
            control = polygon([[sign * 0.5 * dt ** 2 * a, sign * dt * a]
                               for a in (-5.0, 2.0)])
            center = x + sign * dt * v + (30 if i % 9 == 0 else 0)
            radius = (0.25, 2, 15)[i % 3]
            box = [[center + dx * radius, v + dy * radius]
                   for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
            if i % 4 < 2:
                box.reverse()
            target = polygon(box)
            if i % 3 == 1:
                target.intersect_halfspace(1., 0.25, center + 0.25 * v)
            status = kernel(source, control, target, dt, backward)
            yield status, target.get_vertices().tolist()


def run(path, mode):
    cmd = [sys.executable, "-I", __file__, "--worker", mode, str(path)]
    return json.loads(subprocess.check_output(cmd))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--worker", choices=["old", "new"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        root = args.baseline.resolve()
        sys.path.insert(0, str(root))
        import tiv_reach
        if Path(tiv_reach.__file__).resolve().parent != root:
            raise ImportError(f"Missing native extension in {root}")
        kernel = original if args.worker == "old" else tiv_reach.propagate_intersect
        print(json.dumps(list(cases(tiv_reach, kernel)), allow_nan=False))
        return

    if args.candidate is None:
        parser.error("supply the directory containing the new extension")
    import numpy as np
    old = run(args.baseline, "old")
    new = run(args.candidate, "new")
    if len(old) != len(new) or not old:
        raise AssertionError(f"Unexpected result counts {len(old)}, {len(new)}")
    for i, ((status, vertices), (actual, result)) in enumerate(zip(old, new)):
        label = f"case {i // 2}, backward={bool(i % 2)}"
        if status != actual:
            raise AssertionError(f"{label} status {status} != {actual}")
        np.testing.assert_allclose(result, vertices, rtol=0, atol=1e-10, err_msg=label)
    print(f"{len(old)} intersections passed with exact status and vertex atol=1e-10")


if __name__ == "__main__":
    main()
