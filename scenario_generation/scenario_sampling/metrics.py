from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from scenario_generation.common.trajectory import TrajData, StateType as ST


class Metric(ABC):
    def __init__(self):
        self._ego_id: Optional[int] = None

    @abstractmethod
    def evaluate(self, trajectories: TrajData, conf: "BaseParams"):
        pass

    @property
    def ego_id(self):
        if self._ego_id is None:
            raise ValueError("ego_id has to be set!")
        return self._ego_id

    @ego_id.setter
    def ego_id(self, ego_id):
        self._ego_id = ego_id


def _ttc(ego_s: float, leader_s: float, ego_v: float, leader_v: float, min_dist: float):
    return (leader_s - ego_s - min_dist) / (leader_v - ego_v)


def _ttc2(ego_s: float, leader_s: float, ego_v: float, leader_v: float, min_dist: float):
    return (leader_s - ego_s - min_dist) / (leader_v - ego_v) ** 2


class TTC(Metric):

    def __init__(self):
        super().__init__()
        self.max_ttc = 20.0

    def evaluate(self, trajectories: TrajData, conf: "BaseParams"):
        # TODO check whether reshape is correct
        # max time without nan value
        ego_s = trajectories.get_actor_view(self.ego_id, (ST.lon_s,))

        t_max = min(np.where(np.isnan(ego_s))[0])
        if t_max == 0:
            return self.max_ttc

        ego_s = ego_s[:t_max]
        ego_d = trajectories.get_actor_view(self.ego_id, (ST.lat_d,))[:t_max]
        ego_v = trajectories.get_actor_view(self.ego_id, (ST.lon_v,))[:t_max]

        lat_dist = trajectories.get_data_view_by_slots((ST.lat_d,), with_ego=False).reshape(
            [-1, len(trajectories.actor_ids) - 1])[:t_max,:]

        obs_data = trajectories.get_data_view_by_slots((ST.lon_s, ST.lon_v), with_ego=False)[:t_max]
        lw = conf.lane_width_half
        l = conf.length

        def _eval(max_ttc):
            within_lat_range = np.abs(lat_dist - ego_d) \
                               < lw

            ttc: np.ndarray = np.zeros((np.sum(within_lat_range[:])), dtype=np.float64)
            ttc[:] = np.nan
            t_, a_ = np.where(within_lat_range)
            for i, (t, a) in enumerate(zip(t_, a_)):
                ttc[i] = _ttc2(ego_s[t], obs_data[t, a, 0],
                               ego_v[t], obs_data[t, a, 1],
                               l)
            # print(ttc)
            if np.any(ttc > 0.0):
                return min(max_ttc, np.min(ttc[ttc > 0.0]))
            else:
                return max_ttc

        ttc = _eval(self.max_ttc)

        return ttc/conf.dt
