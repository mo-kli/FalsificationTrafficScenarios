"""Measure the fixed polygon workload and actor bounds in the active checkout."""
from statistics import median
from timeit import repeat

import tiv_reach

from native_parity import cases, original
from test_bounds import cases as bound_cases
from scenario_generation.experiment import build
from scenario_generation.scenario_sampling.constraint_system import ConstraintSystem
import random


def measure(name, operation):
    operation()
    samples = repeat(operation, repeat=5, number=3)
    print(f"{name} {median(samples) * 1000 / 3:.3f} ms per batch")


if __name__ == "__main__":
    kernel = getattr(tiv_reach, "propagate_intersect", original)
    measure("1000 polygon pairs including setup", lambda: list(cases(tiv_reach, kernel)))
    template = build("F").scenario_template
    sequence = tuple(next(iter(template.get_all_scene_sequences())))
    system = ConstraintSystem(template, sequence)
    inputs = list(bound_cases(list(template.actors), random.Random(0)))
    measure("2004 actor-bound queries", lambda: [
        system.get_minimal_actor_bounds(scene, bounds)
        for scene in sequence for bounds in inputs
    ])
