"""Exclusive wall seconds for time_search. Run as a standalone, single-threaded process.

Startup starts at script entry. The innermost instrumented boundary owns elapsed
time, including uninstrumented callees and timer overhead. Node methods reset
MCTS attribution to remaining. Instrumentation installation is excluded.
"""
from time import perf_counter

start = perf_counter()
import argparse
import inspect
import json
from functools import wraps
from pathlib import Path

import osqp
import time_search
from motion_planners.reactive_planner.reactive_planner_wrapper import (
    ReactivePlanner, ReactivePlannerSampler, ConstantVelocityPredictor,
)
from scenario_generation.scenario_sampling import nodes
from scenario_generation.scenario_sampling.constraint_system import ConstraintSystem
from scenario_generation.scenario_sampling.reach_set import ReachIntCC


def timed(fn, phase):
    @wraps(fn)
    def call(*args, **kwargs):
        global current, since
        if current == 'setup':
            if fn.__name__ != 'do_rollout':
                return fn(*args, **kwargs)
            now = perf_counter()
            seconds['setup'] = now - since
            current, since = 'remaining', now
        before = perf_counter()
        parent = current
        seconds[parent] += before - since
        current, since = phase, before
        try:
            return fn(*args, **kwargs)
        finally:
            end = perf_counter()
            seconds[current] += end - since
            current, since = parent, end
    return call


def instrument(cls, default):
    for name, method in list(vars(cls).items()):
        phase = default
        if name in ('_propagate_reachsets', '_propagate_reachsets_once', 'repropagate_all',
                    'propagate', 'propagate_repeat'):
            phase = 'forward'
        elif name.startswith(('backpropagate', 'propagate_inverse')):
            phase = 'backward'
        elif name in ('simplify_reachset_vertices', 'reachsets_by_t_max'):
            phase = 'other_reach'
        if inspect.isfunction(method):
            setattr(cls, name, timed(method, phase))
        elif isinstance(method, (classmethod, staticmethod)):
            setattr(cls, name, type(method)(timed(method.__func__, phase)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=time_search.SPECS, default='F')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rollouts', type=int, choices=range(1, 21), default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seconds = dict.fromkeys(('setup', 'osqp_codegen', 'planner_sut', 'planner_wrapper',
                             'constraints', 'forward', 'backward', 'other_reach',
                             'mcts', 'remaining'), 0.0)
    seconds['startup'] = perf_counter() - start
    for _, cls in inspect.getmembers(nodes, inspect.isclass):
        if cls.__module__ == nodes.__name__:
            instrument(cls, 'remaining')
    instrument(time_search.MCTS, 'mcts')
    instrument(ConstraintSystem, 'constraints')
    instrument(ReachIntCC, 'other_reach')
    instrument(ReactivePlannerSampler, 'planner_wrapper')
    instrument(ConstantVelocityPredictor, 'planner_wrapper')
    ReactivePlanner.plan = timed(ReactivePlanner.plan, 'planner_sut')
    osqp.OSQP.codegen = timed(osqp.OSQP.codegen, 'osqp_codegen')
    with time_search.Timeout(45):
        current, since = 'setup', perf_counter()
        result = time_search.measure(args)
        seconds[current] += perf_counter() - since
    result['phase_seconds'] = seconds
    args.output.write_text(json.dumps(result, allow_nan=False) + '\n')
