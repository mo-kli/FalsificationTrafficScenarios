from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
from scenario_generation.scenario_sampling.mcts.logger import NodeStatType


class UpdatePolicy(ABC):
    @abstractmethod
    def __call__(self, Q: Dict[int,float], node_id: int, node_stats: Dict[NodeStatType, any], reward):
        pass


class UpdatePolicyMaxAvg(UpdatePolicy):
    def __init__(self, w_max, w_avg):
        self.w_max = w_max
        self.w_avg = w_avg

    def __call__(self, Q: Dict[int,float], node_id: int, node_stats: Dict[NodeStatType, any], reward):
        if len(node_stats[node_id][NodeStatType.rewards]) > 0:
            rewards = node_stats[node_id][NodeStatType.rewards] + [reward]
            Q[node_id] = self.w_avg * np.average(rewards) + \
                         self.w_max * np.max(rewards)
        else:
            Q[node_id] = reward