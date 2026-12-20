"""Continuous rapid action value estimates for longitudinal actions."""
import itertools
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scenario_generation.common.trajectory import TrajSlotType, StateType


def cRave(dists_state_sq, dists_action_sq, rewards, alpha_s=30, alpha_a=5):
    """
    Implements eq. 6 from: A. Couetoux et al., “Continuous Rapid Action Value Estimates,” vol. 20, pp. 19–31, 2011.
    """
    if rewards is None or len(rewards) == 0:
        return 0
    pdfs = np.exp(-(dists_state_sq / (alpha_s ** 2) + dists_action_sq / (alpha_a ** 2)))
    c_rave = pdfs.dot(rewards) / np.sum(pdfs)
    return c_rave


class StateActionLog:
    def __init__(self):
        self.state_action_rewards: Dict[int, Dict[int, List[Tuple[np.ndarray, float, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )

    @property
    def avg_reward(self):
        rewards = [data[1] for data in itertools.chain.from_iterable(self.state_action_rewards[0].values())]
        return np.average(rewards)

    def register_node(self, init_node, terminal_node: "LongitudinalNode", reward: float):
        actor = terminal_node.prev_actor

        try:
            init_time = init_node.time_fixed
            init_time = max(init_time, 0)
        except:
            init_time = 0

        time_step = terminal_node.time_fixed
        if actor == terminal_node._actor_iterator.order[-1]:
            time_step = time_step - 1

        states = terminal_node.trajectories.get_data_view_by_slots(
            slots=TrajSlotType.CURVILINEAR_LON.value, with_ego=True
        )[: terminal_node.time_fixed + 1, :, :]
        actions = terminal_node.trajectories.get_data_view_by_slots(slots=[StateType.lon_a], with_ego=True)[
            : terminal_node.time_fixed + 1, :, :
        ]
        actor_ids = terminal_node.trajectories.actor_ids
        actor_indices = terminal_node.trajectories.actor_indices(actor_ids)
        for t in range(init_time, time_step + 1):
            for a, a_ind in zip(actor_ids, actor_indices):
                self.state_action_rewards[t][a].append((states[t, :, :], reward, actions[t, a_ind, 0]))

    def get_state_action_distances_rewards(self, node: "LongitudinalNode", action_ref: float):
        state_ref = node.trajectories.get_data_view_by_time_and_slots(
            node.time_fixed, slots=TrajSlotType.CURVILINEAR_LON.value, with_ego=True
        )
        assert not np.any(np.isnan(state_ref))
        dists_state_sq = []
        dists_action = []
        rewards = []
        velocity_factor = 50  # squared factor / 2
        for state, reward, action in self.state_action_rewards[node.time_fixed][node.current_actor]:
            dists_state_sq.append(
                np.average(np.square(state_ref - state), axis=0).dot(np.array([0.5, velocity_factor]))
            )
            dists_action.append(action)
            rewards.append(reward)

        if len(rewards) == 0:
            return None, None, None
        else:
            dists_actions_sq = np.square(np.array(dists_action) - action_ref)

            return np.array(dists_state_sq), dists_actions_sq, np.array(rewards)

    def compute_cRave(self, node: "LongitudinalNode", action_ref: float, alpha_s, alpha_a):
        return cRave(*self.get_state_action_distances_rewards(node, action_ref), alpha_s, alpha_a)
