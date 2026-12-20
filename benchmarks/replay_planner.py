"""Replay F seed 0 planner calls without running search. Only load trusted pickles.

Use --capture once on the reference checkout to record one root rollout.
Run again with the same --cases and --compare pointing to the reference JSON.
"""
import argparse
import copy
import json
from pathlib import Path
import pickle
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from time_search import measure
from motion_planners.reactive_planner.reactive_planner_wrapper import (
    EgoPlannerNotFoundError, ReactivePlannerSampler,
)
from scenario_generation.experiment import build


def capture(path):
    cases = []
    original = ReactivePlannerSampler.plan_next

    def record(self, traj_data, init_time_step):
        cases.append((copy.deepcopy(traj_data), init_time_step,
                      self.coordinate_system()._reference.copy(), self._desired_d))
        return original(self, traj_data, init_time_step)

    with patch.object(ReactivePlannerSampler, "plan_next", record):
        measure(argparse.Namespace(seed=0, scenario="F", rollouts=1))
    validate(cases)
    path.write_bytes(pickle.dumps(cases))


def validate(cases):
    if [t for _, t, _, _ in cases] != list(range(13)):
        raise ValueError("Expected F seed 0 planner calls at steps 0 through 12")
    for _, _, ref, _ in cases:
        np.testing.assert_array_equal(ref, cases[0][2])


def samples(trajectory):
    return dict(cost=float(trajectory.cost),
                cartesian={k: getattr(trajectory.cartesian, k).tolist()
                           for k in "x y theta v a kappa kappa_dot".split()},
                curvilinear={k: getattr(trajectory.curvilinear, k).tolist()
                             for k in "s d theta d_dot d_ddot s_dot s_ddot".split()})


class TracePlanner(ReactivePlannerSampler):
    def check_kinematics(self, trajectories):
        feasible = super().check_kinematics(trajectories)
        # Bundle sorting mutates this list in place.
        self.feasible = feasible.copy()
        return feasible

    def _get_optimal_trajectory(self, bundle, cc, draw_traj_set=False):
        indices = {id(tr): i for i, tr in enumerate(bundle.trajectories)}
        best = super()._get_optimal_trajectory(bundle, cc, draw_traj_set)
        self.attempts.append(dict(
            count=len(indices),
            feasible=[indices[id(tr)] for tr in self.feasible],
            ranked=[indices[id(tr)] for tr in bundle.trajectories],
            collisions=int(self._infeasible_count_collision),
            chosen=None if best is None else indices[id(best)],
            samples=[samples(tr) for tr in self.feasible],
        ))
        return best


def replay(planner, cases, trace=None):
    for data, t, _, desired_d in cases:
        planner._desired_d = desired_d
        if trace is not None:
            planner.attempts = []
        try:
            state = planner.plan_next(data, t)
        except EgoPlannerNotFoundError:
            state = None
        if trace is not None:
            trace.append(dict(step=int(t), attempts=planner.attempts,
                              state=None if state is None else state.tolist()))


def compare(actual, expected, path="trace"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(path + " keys differ")
        for key in expected:
            compare(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        if len(actual) != len(expected):
            raise AssertionError(path + " length differs")
        for i, item in enumerate(expected):
            compare(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float) or (expected is not None and path.endswith(".state")) or (
            ".cartesian." in path or ".curvilinear." in path):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, err_msg=path)
    elif actual != expected:
        raise AssertionError(f"{path}: {actual} != {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="Trusted local pickle")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.capture:
        capture(args.cases)
    cases = pickle.loads(args.cases.read_bytes())
    validate(cases)
    root = build("F")
    params = (root.scenario_template.conf, root.ego_vehicle_predictor,
              cases[0][2], root.scenario_template)
    planner = ReactivePlannerSampler(*params)
    replay(planner, cases)
    times = []
    for _ in range(args.repeats):
        start = perf_counter()
        replay(planner, cases)
        times.append(perf_counter() - start)
    trace = []
    replay(TracePlanner(*params), cases, trace)
    result = dict(seconds=times, median_seconds=median(times))
    print(json.dumps(result))
    if args.compare:
        compare(trace, json.loads(args.compare.read_text())["trace"])
        print("Planner trace matches")
    args.output.write_text(json.dumps(dict(result, trace=trace), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
