from typing import Dict, Tuple

import numpy as np
from scenario_generation.common.trajectory import TrajData, StateType as ST
from scenario_generation.scenario_sampling.reach_set import ReachIntCC
from scenario_generation.abstract_scenarios.scenario import AbstractScenario
from scenario_generation.scenario_sampling.util import TemplateComplianceError, FailureCriterionError


def is_compliant(trajectory: np.ndarray, actor_id: int, reachsets: Dict[int, Dict[int, ReachIntCC]]):
    """"""
    t_min = min(reachsets)
    t_max = max(reachsets)
    for t in range(t_max, t_min, -1):
        if not reachsets[t][actor_id].point_within(trajectory[t-t_min]):
            return False

    return True


def is_compliant_at_final_time(trajectory: TrajData, actor_id: int, reachsets: Dict[int, Dict[int, ReachIntCC]]):
    t_max = max(reachsets)
    if not reachsets[t_max][actor_id].point_within(trajectory.get_state(t_max, actor_id, (ST.lon_s, ST.lat_d))):
        return False

    return True


class EgoMonitor:
    def __init__(self, scenario_template: AbstractScenario):
        """
        :param failure_criteria: defines for each scene a list of relations that need to be fulfilled for a failure.
            Not every scene needs to have failure criterion"""
        self.scenario_template = scenario_template
        self.ego_id = scenario_template.ego_actors[0]

    def check_failure(self, scene_id: int, scene_sequence: Tuple[int, ...], node, raise_error=True) -> bool:
        if scene_id == scene_sequence[-1]:# or (hasattr(node, "time_fixed") and node.time_fixed >= 30):
            if raise_error:
                raise FailureCriterionError(node=node)
            else:
                return True
        return False

    def _check_lon_compliance(self, next_state: np.ndarray, reachset_lon):
        """Checks whether actor state is within reachable set"""
        # plt.figure()
        # draw_polyh(reachset_lon)
        # plt.scatter(next_state[0], next_state[1])
        # plt.title(f"within: {reachset_lon.point_within(next_state[:2], x_tol= 1e-2, y_tol=1e-1)}")
        # plt.show()
        return reachset_lon.point_within(next_state[:2], x_tol= 1e-2, y_tol=1e-1)

    def _check_lat_lane_bounds(self, state_lon, state_lat, scene_id, scene_sequence):
        bounds_lat = self.scenario_template.get_lane_bounds_lat_at_lon(state_lon[0], scene_id, self.ego_id,
                                                                       scene_sequence)
        return bounds_lat[0] <= state_lat[0] <= bounds_lat[1]

    def check_all(self, state_lon, state_lat, reachset_lon, scene_id, scene_sequence, node: "HierarchicalNode"):
        if not (self._check_lon_compliance(state_lon, reachset_lon) and
                self._check_lat_lane_bounds(state_lon, state_lat, scene_id, scene_sequence)):
            raise TemplateComplianceError
        self.check_failure(scene_id, scene_sequence, node=node)