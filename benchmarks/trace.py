"""Run from either checkout with that checkout first on PYTHONPATH."""
import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scenario_generation.experiment import (
    SPECS, FalsificationError, MCTS, NodeStatType, Timeout, TivConf, build,
)
from scenario_generation.scenario_sampling.nodes import LongitudinalNode, TemplateNode


def snapshot(path):
    return [[type(node).__name__, node.value] for node in path]


class TraceTree(MCTS):
    def _select(self, node):
        path, error = super()._select(node)
        self.record["selections"].append([snapshot(path), type(error).__name__ if error else None])
        return path, error

    def normalize_reward(self, reward, node):
        self.record["raw_reward"] = reward
        return super().normalize_reward(reward, node)

    def _backpropagate(self, path, terminal_node, reward):
        super()._backpropagate(path, terminal_node, reward)
        stats = self.logger.sequential_stats[-1]
        trajectory = stats.get(NodeStatType.trajectories)
        if trajectory is not None:
            trajectory = np.asarray(getattr(trajectory, "data", trajectory)).copy()
        self.record.update(
            path=snapshot(path), reward=reward, terminal=type(terminal_node).__name__,
            steps=stats[NodeStatType.sim_steps], falsified=stats[NodeStatType.falsifying],
            trajectory=trajectory, visits=[[self.N.get(n), self.Q.get(n)] for n in path],
        )


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    root = build(args.scenario)
    conf = TivConf()
    conf.mcts_exploration_weight = 1.5
    conf.criticality_metric.ego_id = root.scenario_template.ego_actors[0]
    tree = TraceTree(conf=conf)
    records = []
    add_step = TemplateNode.add_time_step
    set_state = LongitudinalNode.set_state

    def step(self, time_step, scene_id, reachsets):
        add_step(self, time_step, scene_id, reachsets)
        vertices = [[a, np.array(r.poly_reach.get_vertices())] for a, r in sorted(reachsets.items())]
        tree.record["geometry"].append([time_step, scene_id, vertices])

    def state_change(self, input, state):
        set_state(self, input, state)
        tree.record["inputs"].append([input, None if state is None else np.array(state)])

    with patch.object(TemplateNode, "add_time_step", step), patch.object(
            LongitudinalNode, "set_state", state_change):
        for _ in range(args.rollouts):
            tree.record = dict(selections=[], inputs=[], geometry=[])
            records.append(tree.record)
            try:
                tree.do_rollout(root)
            except FalsificationError:
                break
    return dict(scenario=args.scenario, seed=args.seed, rollouts=records)


def clean(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SPECS, default="F")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollouts", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Timeout(65):
        result = clean(run(args))
    args.output.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
