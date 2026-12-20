import copy
import math
import time
from copy import deepcopy
from typing import Optional

import numpy as np
from commonroad.scenario.lanelet import LaneletNetwork

from commonroad.scenario.obstacle import ObstacleType
from commonroad.scenario.scenario import ScenarioID
from commonroad.scenario.trajectory import State
from commonroad.visualization.mp_renderer import MPRenderer

from commonroad_dc.pycrcc import CollisionChecker, TimeVariantCollisionObject, RectAABB

from commonroad_rp.parameter import VehModelParameters, TimeSampling, PositionSampling, VelocitySampling, SamplingSet
from commonroad_rp.reactive_planner import ReactivePlanner
from matplotlib import pyplot as plt

from scenario_generation.common.lanes import LaneID
from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase
from motion_planners.motion_planner import Planner, Predictor, EgoPlannerNotFoundError
from scenario_generation.common.trajectory import TrajSlotType, TrajData, StateType


class ConstantVelocityPredictor(Predictor):
    def __init__(self, prediction_horizon: float, dt: float, lanelet_network: Optional[LaneletNetwork],
                 max_lateral_deviation=3.0, debug=False):
        super().__init__(dt, prediction_horizon, lanelet_network)
        self.prediction_horizon = prediction_horizon
        self.max_lateral_deviation = max_lateral_deviation
        self.N = math.ceil(self.prediction_horizon / dt)
        self._slots = (StateType.lon_s, StateType.lon_v, StateType.lat_d, StateType.lat_v)
        self.n_slots = len(self._slots)
        self.debug = debug
        self.lanelet_network: Optional[LaneletNetwork] = lanelet_network

    @classmethod
    def from_conf(cls, conf: ScenarioSamplingParamsBase, max_lateral_deviation, lanelet_network=None):
        t_h = cls._harmonize_dt_and_horizon(conf.ego_planner_kwargs["dt"], conf.ego_planner_kwargs["t_h"])
        return cls(t_h, conf.ego_planner_kwargs["dt"], lanelet_network, max_lateral_deviation, debug=conf.debug_planner)

    def predict(self, traj_data: TrajData, length: float, width: float, init_time: int = -1,
                save_predicted_scenario=False):
        states = np.empty(shape=[self.N, traj_data.n_actors - 1, self.n_slots], dtype=np.float)
        # get init state
        states[0, :, :] = np.copy(
            traj_data.get_data_view_by_time_and_slots(time_step=init_time, slots=self._slots, with_ego=False))
        max_lat_s = states[0, :, 2] + self.max_lateral_deviation
        min_lat_s = states[0, :, 2] - self.max_lateral_deviation
        v_lon = states[0, :, 1]
        v_lat = states[0, :, 3]
        states[:, :, 1] = v_lon
        states[:, :, 3] = v_lat
        times = np.arange(1, self.N)[:, None]
        states[1:, :, 0] = states[0, :, 0] + v_lon * self.dt * times
        states[1:, :, 2] = np.maximum(min_lat_s, np.minimum(
            max_lat_s, states[0, :, 2] + v_lat * self.dt * times))

        traj_data_predicted = TrajData.init_curvilinear(self.N, traj_data.non_ego_actor_ids, init_time_step=init_time,
                                                        dt=self.dt)
        for actor in traj_data_predicted.actor_ids:
            traj_data_predicted.set_trajectory(states[:, traj_data_predicted.get_actor_ind(actor), :], actor,
                                               self._slots)

        self.traj_data_predicted = traj_data_predicted

        if save_predicted_scenario is True:
            predicted_scenario = traj_data_predicted.convert_to_cr_scenario(
                length, width, ScenarioID(), self.lanelet_network, ObstacleType.CAR)
            # if self.debug:
            self.predicted_scenario = predicted_scenario

        cc = CollisionChecker()
        tvs = []
        w_half = width * 0.6
        for t, state in enumerate(states):
            for a_ind in range(state.shape[0]):
                if t == 0:
                    tvs.append(TimeVariantCollisionObject(init_time))
                l_half = length * 0.5 + 0.5 * 0.5 * (
                            t * self.dt) ** 2  # with a=1.0 # added two meters in front to avoid risky merges
                # TODO: works only for approx. axis-aligned shapes!!
                shape = RectAABB(l_half, w_half, state[a_ind, 0] + 2, state[a_ind, 2])
                tvs[a_ind].append_obstacle(shape)
        for tv in tvs:
            cc.add_collision_object(tv)
        return cc


class DefSamplingSet(SamplingSet):
    """
    Class representing the default Sampling steps
    """

    def __init__(self, dt, horizon, min_dt: int):
        sampling_level = 2
        t_samples = TimeSampling(min_dt * dt, horizon, sampling_level, dt)
        d_samples = PositionSampling(-3.5, 0, sampling_level)
        v_samples = VelocitySampling(0., 15.0, sampling_level)
        super(DefSamplingSet, self).__init__(t_samples, d_samples, v_samples)


class ReactivePlannerSampler(Planner, ReactivePlanner):
    def __init__(self, conf: ScenarioSamplingParamsBase, predictor: Predictor, reference_path: np.ndarray,
                 scenario_template: "AbstractScenario"):
        Planner.__init__(self, conf, predictor, scenario_template)
        vehicle_parameters = VehModelParameters(a_max=conf.a_max_total, veh_length=conf.length, veh_width=conf.width)

        t_h = predictor.prediction_horizon
        ego_planner_kwargs = copy.copy(conf.ego_planner_kwargs)
        del ego_planner_kwargs["dt"]
        # dt = 0.1
        ReactivePlanner.__init__(self, dt=predictor.dt, N=round(t_h / predictor.dt),
                                 collision_check_in_cl=True, vehicle_parameters=vehicle_parameters,
                                 **ego_planner_kwargs)
        self.predictor: Predictor = predictor
        self.set_reference_path(reference_path)

        # initialize lateral target position, if provided in scenario template
        self._desired_d: float = 0.0
        self._init_desired_d_from_scenario_template()

        self.planned_trajs = {}
        sub_steps = conf.dt / predictor.dt
        assert np.isclose(sub_steps % 1.0, 0.0), f"time step of conf {conf.dt} needs to be a multiple " \
                                                 f"of time step {predictor.dt} of predictor!"
        self.sub_steps = round(sub_steps)
        self._DEBUG = conf.debug_planner
        self._debug_videos_planning_cycles = conf.debug_videos_planning_cycles

    def _init_desired_d_from_scenario_template(self):
        actor = self.scenario_template.ego_actors[0]
        planner_kwargs = self.scenario_template.actors[actor].planner_kwargs
        if "target_lane" in planner_kwargs:
            sec_id = self.scenario_template.lane_section_network.get_section_id(planner_kwargs["target_lane"][0])
            lane = self.scenario_template.lane_section_network.get_lane(
                LaneID(sec_id, planner_kwargs["target_lane"][1]))
            for v in lane.center_line:
                try:
                    self._desired_d = self.coordinate_system()._ccosy.convert_to_curvilinear_coords(v[0], v[1])[1]
                except ValueError:
                    continue

                break

    @property
    def store_planned_traj(self):
        return self._DEBUG or self._debug_videos_planning_cycles

    def plan_next(self, traj_data: TrajData, init_time_step: int) -> np.ndarray:
        """
        :param traj_data:
        :param init_time_step:
        :param _desired_d:
        :return: array with curvilinear states for next time step
        """
        cc = self.predictor.predict(traj_data, init_time=init_time_step, length=self._length, width=self._width,
                                    save_predicted_scenario=self.store_planned_traj)

        # StateType.lon_s, StateType.lon_v, StateType.lon_a, StateType.lat_d, StateType.lat_v, StateType.lat_a
        state_array = traj_data.get_state(init_time_step, traj_data.ego_id, TrajSlotType.CURVILINEAR.value)
        # state_array[3] = 0.0
        state_cl = (state_array[:3], state_array[3:])
        state = State(time_step=init_time_step, velocity=np.linalg.norm(state_array[[0, 3]]),
                      position=np.array([state_array[0], state_array[3]]))
        # state_saved = deepcopy(state)
        self.set_desired_velocity(state_array[1])
        # self._desired_d = self._desired_d  #state_array[3]
        # rnd = MPRenderer()
        # cc.draw(rnd, draw_params={})
        # state.draw(rnd)
        # rnd.render(show=True)
        # plt.show(block=True)

        if not self.store_planned_traj:
            sample = self.plan(state, cc, state_cl, return_sample=True)
            if sample is None:
                raise EgoPlannerNotFoundError
            curve = sample.curvilinear
            i = self.sub_steps
            return np.array([[curve.s[i], curve.s_dot[i], curve.s_ddot[i]],
                             [curve.d[i], curve.d_dot[i], curve.d_ddot[i]]])

        res = self.plan(state, cc, state_cl, draw_traj_set=False)
        if self.store_planned_traj and res is not None:
            self.planned_trajs[init_time_step] = res[1]

        if res is None:
            raise EgoPlannerNotFoundError

        return np.array([res[2][self.sub_steps], res[3][self.sub_steps]])
