"""Build the seven recovered scenarios or run one seeded search."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from config_scenario_generation.scenario_sampling.tiv_experiment_config import TivConf
from scenario_generation.abstract_scenarios.scenario import AbstractScenario
from scenario_generation.common.util import Timeout
from scenario_generation.scenario_sampling.mcts.logger import NodeStatType
from scenario_generation.scenario_sampling.mcts.mcts import MCTS
from scenario_generation.scenario_sampling.nodes import ScenarioRoot
from scenario_generation.scenario_sampling.util import FalsificationError

SPECS = dict(zip("ABCDEFG", (
    "merging_crash_from_behind2", "merging_crash_from_behind2_3v",
    "merging_crash_from_behind_3v", "onramp_merging_frontal_crash",
    "common_lane_change", "cutting_into_ego_lane", "cutting_double_into_ego_lane",
)))
SPECS["C-appendix"] = "appendix_c"
DIRECTORY = Path(__file__).resolve().parents[1] / "scripts/scenario_sampling/specifications"


def build(letter):
    path, = DIRECTORY.glob("*/" + SPECS[letter] + ".json")
    template, s, v = AbstractScenario.from_spec_file(str(path))
    return ScenarioRoot(template, s_intervals=s, v_intervals=v)


def run(args):
    np.random.seed(args.seed)
    random.seed(args.seed)
    root = build(args.scenario)
    conf = TivConf()
    conf.mcts_exploration_weight = args.weight
    conf.criticality_metric.ego_id = root.scenario_template.ego_actors[0]
    tree = MCTS(conf=conf)
    node = root
    schedule = [500, 10, 100, 50] if args.trial else [1]
    status = "budget"
    start = time.monotonic()
    try:
        with Timeout(2700 if args.trial else 60):
            for choice in range(20 if args.trial else 1):
                if node.is_terminal:
                    status = "terminal"
                    break
                for _ in range(schedule[min(choice, len(schedule) - 1)]):
                    tree.do_rollout(node)
                if args.trial:
                    node = tree.choose(node)
    except FalsificationError:
        status = "falsified"
    except TimeoutError:
        status = "timeout"
    stats = tree.logger.sequential_stats
    return dict(vars(args), status=status, seconds=time.monotonic() - start,
                rollouts=len(stats), steps=sum(int(s[NodeStatType.sim_steps]) for s in stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=SPECS)
    parser.add_argument("--seed", type=int, choices=range(18), default=0)
    parser.add_argument("--weight", type=float, choices=(1.2, 1.5, 1.8), default=1.5)
    parser.add_argument("--trial", action="store_true", help="enable a 45-minute trial")
    args = parser.parse_args()
    if args.scenario:
        print(json.dumps(run(args)))
    elif args.trial:
        parser.error("--trial requires a scenario")
    else:
        for letter, name in SPECS.items():
            root = build(letter)
            print(letter, name, "ego", root.scenario_template.ego_actors)


if __name__ == "__main__":
    main()
