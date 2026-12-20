import copy
import math
from enum import Enum, IntEnum
from functools import lru_cache
from typing import List, Union, Iterable, Tuple, Dict

import numpy as np
from cached_property import cached_property
from commonroad.common.util import Interval
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.lanelet import LaneletNetwork
from commonroad.scenario.obstacle import ObstacleType, DynamicObstacle
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import State, Trajectory
from scenario_generation.common.lanes import ReferencePath


class StateType(IntEnum):
    lon_s = 0
    lon_v = 1
    lon_a = 2
    lat_d = 3
    lat_v = 4
    lat_a = 5


ST = StateType


class TrajSlotType(Enum):
    CURVILINEAR = (ST.lon_s, ST.lon_v, ST.lon_a, ST.lat_d, ST.lat_v, ST.lat_a)
    CURVILINEAR_LAT = (ST.lat_d, ST.lat_v)
    CURVILINEAR_LAT_ACC = (ST.lat_d, ST.lat_v, ST.lat_a)
    CURVILINEAR_LON = (ST.lon_s, ST.lon_v,)
    CURVILINEAR_LON_ACC = (ST.lon_s, ST.lon_v, ST.lon_a)
    CURVILINEAR_STATES = (ST.lon_s, ST.lon_v, ST.lat_d, ST.lat_v)


class TrajData:
    """"
    Efficiently stores and manipulates trajectories of vehicles in numpy arrays
    of the shape = (time_steps, n_actors, n_states).
    """

    def __init__(self, slot_type: TrajSlotType, data: np.ndarray, actor_ids: List[int], dt, init_time_step: int = 0,
                 ego_id=None):
        # dtype = [("time_step", "uint8")] + [(s, "float64") for s in slots]
        self.slot_type = slot_type
        self.slots = slot_type.value
        self.data: np.ndarray = data
        if ego_id is not None:
            assert ego_id == actor_ids[0]
        self.actor_ids: List[int] = actor_ids
        # self.missing_data = set()
        self._ego_id = ego_id
        self.dt = dt
        self.init_time_step = init_time_step

    def time_ind(self, time_step: Union[np.ndarray, int]):
        return time_step - self.init_time_step

    @cached_property
    def non_ego_actor_ids(self):
        return [a for a in self.actor_ids if a != self.ego_id]

    @property
    def n_time_steps(self):
        return self.data.shape[0]

    @property
    def n_actors(self):
        return len(self.actor_ids)

    @classmethod
    def init(cls, slot_type: TrajSlotType, time_steps: int, actor_ids: Iterable[int], init_time_step: int,
             dt: float, ego_id: int):
        data: np.ndarray = np.empty([time_steps, len(actor_ids), len(slot_type.value)])
        data[:] = np.nan
        return cls(slot_type, data, list(actor_ids), dt, init_time_step, ego_id=ego_id)

    @classmethod
    def init_curvilinear(cls, time_steps: int, actor_ids: Iterable[int], init_time_step: int, dt: float,
                         ego_id: int = None):
        return cls.init(TrajSlotType.CURVILINEAR, time_steps=time_steps, actor_ids=actor_ids, dt=dt,
                        init_time_step=init_time_step, ego_id=ego_id)

    @classmethod
    def copy_from_slots(cls, traj_data: "TrajData", slot_type: TrajSlotType, with_ego: bool = True):
        """Create new TrajData object containing only the defined slots."""
        data = np.copy(traj_data.get_data_view_by_slots(slot_type.value, with_ego=with_ego))
        actor_ids = [a for a in traj_data.actor_ids if with_ego is True or a != traj_data.ego_id]
        return cls(slot_type, data, actor_ids, traj_data.dt, traj_data.init_time_step,
                   ego_id=traj_data.ego_id if with_ego is True else None)

    @classmethod
    def copy_from_slots_and_time_step(cls, traj_data: "TrajData", slot_type_copy: TrajSlotType, slot_type: TrajSlotType,
                                      time_step: int, with_ego: bool = True):
        """Create new TrajData object containing only the defined slots."""
        data = np.copy(traj_data.get_data_view_by_time_and_slots(time_step=time_step,
                                                                 slots=slot_type_copy.value, with_ego=with_ego))
        actor_ids = [a for a in traj_data.actor_ids if with_ego is True or a != traj_data.ego_id]
        ego_id = traj_data.ego_id if with_ego else None
        td = TrajData.init(slot_type, time_steps=1, actor_ids=actor_ids, dt=traj_data.dt, init_time_step=time_step,
                           ego_id=ego_id)
        td.set_data(data, actor_ids, slot_type_copy.value, time_step)
        return td

    def __copy__(self):
        tmp = TrajData(self.slot_type,
                       data=np.copy(self.data),
                       actor_ids=self.actor_ids,
                       init_time_step=self.init_time_step,
                       dt=self.dt)
        tmp._ego_id = self._ego_id
        # tmp.missing_data = copy.deepcopy(self.missing_data)
        return tmp

    @property
    def ego_id(self):
        return self._ego_id

    @ego_id.setter
    def ego_id(self, ego_id):
        actor_ids_prev = copy.deepcopy(self.actor_ids)
        del self.actor_ids[self.actor_ids.index(ego_id)]
        self.actor_ids = [ego_id] + self.actor_ids
        self.data[:, :, :] = self.data[[actor_ids_prev.index(a) for a in self.actor_ids], :, :]

    def get_slot_ind(self, slot: StateType):
        return self.slots.index(slot)

    def get_slot_indices(self, slots):
        a = any([s not in self.slots for s in slots])
        try:
            return tuple(self.slots.index(s) for s in slots)
        except ValueError as e:
            if any([s not in self.slots for s in slots]):
                raise ValueError(f"{set(slots).difference(set(self.slots))} not in {self.slots}!")
            else:
                raise e

    @lru_cache(10)
    def get_actor_ind(self, actor_id: int):
        # if actor_id not in self.actor_ids:
        #     self.missing_data |= {tuple((actor_id, s)) for s in self.slots}

        return self.actor_ids.index(actor_id)

    def actor_indices(self, actor_ids: List[int]):
        # if actor_id not in self.actor_ids:
        #     self.missing_data |= {tuple((actor_id, s)) for s in self.slots}

        return tuple(self.get_actor_ind(a) for a in actor_ids)

    @cached_property
    def actor_ind_after_ego(self):
        for i, a in enumerate(self.actor_ids):
            if a != self.ego_id:
                return i

    def set_trajectory(self, trajectory: np.ndarray, actor_id: int, slots: Tuple[StateType, ...]):
        self.data[-trajectory.shape[0]:,
        self.get_actor_ind(actor_id),
        self.get_slot_indices(slots)] \
            = trajectory
        # self.missing_data -= {tuple((actor_id, s)) for s in slots}

    def set_value(self, value: float, actor_id: int, slot: StateType, time: int):
        self.data[self.time_ind(time),
                  self.get_actor_ind(actor_id),
                  self.get_slot_ind(slot)] \
            = value
        # self.missing_data.remove((actor_id, slot))

    def set_values(self, values: np.ndarray, actor_id: int, slots: Tuple[StateType, ...], time: int):
        self.data[self.time_ind(time),
                  self.get_actor_ind(actor_id),
                  self.get_slot_indices(slots)] \
            = values

    def set_data(self, data: np.ndarray, actor_ids: list, slots: tuple, time_step: int):
        self.data[
            np.ix_([self.time_ind(time_step)], self.actor_indices(actor_ids), self.get_slot_indices(slots))] = data

    def update_trajectory_with_traj_data(self, traj_data_other: "TrajData", slots: tuple = None, time_step=None,
                                         with_ego=True):
        """update trajectory data with data from other TrajData"""
        slots = slots if slots is not None else traj_data_other.slots
        slots_indices_self = self.get_slot_indices(slots)
        slots_indices_other = traj_data_other.get_slot_indices(slots)
        a_id_other = [traj_data_other.get_actor_ind(a) for a in traj_data_other.actor_ids if
                      with_ego is True or a != traj_data_other.ego_id]
        a_id_self = [self.get_actor_ind(a) for a in traj_data_other.actor_ids if
                     with_ego is True or a != traj_data_other.ego_id]
        if time_step is None:
            t_max = min(self.data.shape[0], traj_data_other.data.shape[0])
            try:
                self.data[np.ix_(range(0, t_max), a_id_self, slots_indices_self)] = \
                    traj_data_other.data[np.ix_(range(0, t_max), a_id_other, slots_indices_other)]
            except:
                raise ValueError("§SSDF\n\n\nsdfsdfsdf")
        else:
            self.data[np.ix_([self.time_ind(time_step)],
                             a_id_self, slots_indices_self)] = \
                traj_data_other.data[np.ix_([traj_data_other.time_ind(time_step)],
                                            a_id_other, slots_indices_other)]

    def get_value(self, actor_id: int, time_step: int, slot: StateType):
        return self.data[self.time_ind(time_step), self.get_actor_ind(actor_id), self.get_slot_ind(slot)]

    def get_actor_view(self, actor_id: int, slots):
        return self.data[:, self.get_actor_ind(actor_id), self.get_slot_indices(slots)]

    def get_data_view(self, actor_ids: Tuple[int], slots):
        return self.data[np.ix_(range(self.data.shape[0]), self.actor_indices(actor_ids), self.get_slot_indices(slots))]

    def get_data_view_by_slots(self, slots: tuple, with_ego: True):
        if with_ego is True:
            return self.data[:, :, self.get_slot_indices(slots)]
        else:
            return self.data[:, 1:, self.get_slot_indices(slots)]

    def get_data_view_by_time_and_slots(self, time_step: int, slots: tuple = None, with_ego: True = False):
        if slots is None:
            slots = self.slots

        if with_ego is True:
            return self.data[self.time_ind(time_step), :, self.get_slot_indices(slots)].T
        else:
            return self.data[self.time_ind(time_step), self.actor_ind_after_ego:, self.get_slot_indices(slots)].T

    def get_state(self, time_step: Union[np.ndarray, int], actor_id, slots) -> np.ndarray:
        return self.data[self.time_ind(time_step), self.get_actor_ind(actor_id), self.get_slot_indices(slots)].flatten()

    def convert_to_cr_scenario(self, lengths, widths, scenario_id, lanelet_network: Union[LaneletNetwork, None],
                               obstacle_type: ObstacleType = ObstacleType.CAR, time_interval: Interval = None,
                               cosys: Dict[int, ReferencePath] = None) -> Scenario:

        cr_scenario = Scenario(dt=self.dt, scenario_id=scenario_id)
        if lanelet_network is not None:
            cr_scenario.add_objects(lanelet_network)

        for actor_id in self.actor_ids:
            if self.slot_type == TrajSlotType.CURVILINEAR:
                states = self.get_actor_view(actor_id=actor_id, slots=(ST.lon_s, ST.lon_v, ST.lat_d, ST.lat_v,))
            else:
                raise NotImplementedError
            ori = 0
            state_list = []

            if cosys is not None:
                positions = cosys[actor_id].convert_to_cart_coords([s[[0, 2]] for s in states], debug_plot=False)
                states[:] = np.nan
                states[:positions.shape[0], 0] = positions[:, 0]
                states[:positions.shape[0]-1, 1] = np.diff(positions[:, 0], axis=0)
                states[:positions.shape[0], 2] = positions[:, 1]
                states[:positions.shape[0]-1, 3] = np.diff(positions[:, 1], axis=0)

            for tt, state_array in enumerate(states):

                if time_interval is not None and tt + self.init_time_step not in time_interval:
                    continue
                vel_vec = np.array([state_array[1], state_array[3]])
                # update orientation only if not in standstill
                if np.any(np.isnan(state_array[:3])):
                    continue
                if np.any(1e-4 < np.abs(vel_vec)) and not np.any(np.isnan(state_array)):
                    ori = math.atan2(state_array[3], state_array[1])

                if np.any(np.isnan(state_array)):
                    if len(state_list)>0:
                        break
                    else:
                        continue
                # if actor_id != 1 and state_list:
                #     ori = 0
                #     try:
                #         state_array[2] = state_list[0].position[1]
                #     except:
                #         pass
                state_list.append(State(
                    **{'position': state_array[[0, 2]], 'orientation': ori,  # 'acceleration': a_tmp[tt],
                       'time_step': tt + self.init_time_step, 'velocity': np.linalg.norm(vel_vec)}))

            shape = Rectangle(length=lengths, width=widths)
            if len(state_list) > 1:
                traj = Trajectory(initial_time_step=state_list[1].time_step, state_list=state_list[1:])
                tp = TrajectoryPrediction(traj, shape=shape)
            else:
                tp = None

            assert actor_id not in cr_scenario._id_set
            dyn_obs = DynamicObstacle(actor_id, obstacle_type, obstacle_shape=shape,
                                      initial_state=state_list[0], prediction=tp)
            cr_scenario.add_objects(dyn_obs)

        return cr_scenario

    @classmethod
    def combine_data_at_time(cls, traj1: "TrajData", traj2: "TrajData", slots_1: TrajSlotType, slots_2: TrajSlotType,
                             combined_slot_type: TrajSlotType, time_step: int, with_ego2=True):

        self = cls.copy_from_slots_and_time_step(traj1, slots_1, combined_slot_type, time_step, with_ego=True)
        self.update_trajectory_with_traj_data(traj2, slots_2.value, time_step=time_step, with_ego=with_ego2)
        return self

    @classmethod
    def combine_data(cls, traj1: "TrajData", traj2: "TrajData", slots_2: TrajSlotType, with_ego2=True):
        self = copy.deepcopy(traj1)
        self.update_trajectory_with_traj_data(traj2, slots_2.value, with_ego=with_ego2)
        return self

    def __str__(self):
        actor_trajs = {a: self.get_actor_view(a, self.slots) for a in self.actor_ids}
        return f"TrajData: slots={self.slots}\ninit_time={self.init_time_step}\nn_time_steps: {self.data.shape[0]}\n" \
               f"actor_trajs:{actor_trajs}"
