"""Measure setup and successive root rollouts, excluding module imports."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from scenario_generation.experiment import (
    SPECS, FalsificationError, MCTS, NodeStatType, Timeout, TivConf, build,
)


def measure(args):
    start = perf_counter()
    np.random.seed(args.seed)
    random.seed(args.seed)
    root = build(args.scenario)
    conf = TivConf()
    conf.mcts_exploration_weight = 1.5
    conf.criticality_metric.ego_id = root.scenario_template.ego_actors[0]
    tree = MCTS(conf=conf)
    ready = perf_counter()
    durations = []
    status = "budget"
    for _ in range(args.rollouts):
        before = perf_counter()
        try:
            tree.do_rollout(root)
        except FalsificationError:
            status = "falsified"
        except TimeoutError:
            status = "timeout"
            break
        durations.append(perf_counter() - before)
        if status == "falsified":
            break
    total = perf_counter() - start
    return dict(scenario=args.scenario, seed=args.seed, requested=args.rollouts,
                status=status, setup_seconds=ready - start, rollout_seconds=durations,
                total_seconds=total, rewards=[float(r) for r in tree.logger.all_rewards],
                steps=[int(s[NodeStatType.sim_steps]) for s in tree.logger.sequential_stats])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SPECS, default="F")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollouts", type=int, choices=range(1, 21), default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Timeout(65):
        result = measure(args)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
