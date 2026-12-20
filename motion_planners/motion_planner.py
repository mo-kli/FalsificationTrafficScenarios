import abc
import math
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Optional, Union

import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.lanelet import LaneletNetwork
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.pycrcc import CollisionChecker
from matplotlib import pyplot as plt

from scenario_generation.common.trajectory import TrajData, StateType
# from scenario_generation.scenario_sampling.reach_set import ReachIntCC
# from scenario_generation.scenario_sampling.nodes import LongitudinalNode
from scenario_generation.visualization.scenario import vis_scenarios


class Planner(ABC):
    def __init__(self, conf: "ScenarioSamplingParamsBase", predictor, scenario_template: "AbstractScenario"):
        self.conf = conf
        self.predictor: Predictor = predictor
        self.scenario_template = scenario_template

    @abstractmethod
    def plan_next(self, traj_data: TrajData, init_time_step: int) -> np.ndarray:
        pass


class PlannerResult:
    def __init__(self, node: "LongitudinalNode"=None, planner=Planner):
        self.node: "LongitudinalNode" = node
        self.planner: Planner = planner

    def visualize_planning_cycle(self, t0=-1, plan=True):
        node = self.node
        if plan is True:
            node._plan_ego_step(t0, apply=False, save_predicted_scenario=True)

        self.t0 = t0
        self.a_ids = self.planner.predictor.traj_data_predicted.actor_ids
        self.traj_tmp = self.planner.predictor.traj_data_predicted.get_data_view(self.a_ids,
                                                                                 (StateType.lon_s, StateType.lon_v))
        self.ego_id = self.node.trajectories.ego_id
        planned_traj = self.node.ego_planner.planned_trajs[t0]
        predicted_scenario = deepcopy(node.ego_planner.predictor.predicted_scenario)

        if predicted_scenario is None:
            return

        obstacle_shape = Rectangle(length=self.planner._length, width=self.planner._width)
        traj_ = Trajectory(initial_time_step=planned_traj.initial_time_step, state_list=planned_traj.state_list[:])
        ego_obs = DynamicObstacle(self.ego_id, obstacle_type=ObstacleType.CAR,
                                  obstacle_shape=obstacle_shape, initial_state=planned_traj.state_list[0],
                                  prediction=TrajectoryPrediction(traj_, shape=obstacle_shape))
        predicted_scenario.add_objects(ego_obs)
        vis_scenarios([predicted_scenario], node.ego_planner.predictor.N,
                      node.ego_planner.planned_trajs,
                      title=f"planned trajectory and prediction at time {t0}-d0={traj_.state_list[0].position[1]}",
                      plot_funcs=([self.reachset_plotter, self.trajectory_plotter],),
                      loops=1, dt_frame=100, frame_steps=2, t0=t0,
                      vehicle_colors=self.node.actor_colors)

    def reachset_plotter(self, t, dt, ax):
        if t != self.t0:
            return
        ax.clear()
        self.node.plot_reachsets_pos(t0=0, tf=self.node.time_max, figure=ax,
                                     plot_next_feasibility=False)
        plt.draw()

    def trajectory_plotter(self, t, dt, ax):
        delta_t = self.node.con_sys.conf.dt

        try:
            dt_steps = self.node.ego_planner.sub_steps
            t_tmp = t * dt_steps - self.t0 * dt
            dt_tmp = t_tmp + dt * dt_steps

            for i, a in enumerate(self.a_ids):
                plt.plot(
                    [self.traj_tmp[t_tmp,i,0],
                     self.traj_tmp[dt_tmp,i,0]],
                    [delta_t*t, delta_t*(t + dt)], c=self.node.actor_colors[a])

            ego_traj = self.node.ego_planner.planned_trajs[self.t0].state_list
            plt.plot(
                [ego_traj[t_tmp].position[0],
                 ego_traj[dt_tmp].position[0]],
                [delta_t*t, delta_t*(t + dt)],
                c=self.node.actor_colors[self.ego_id])
        except IndexError:
            pass


class Predictor(abc.ABC):
    def __init__(self, dt: float, prediction_horizon: float, lanelet_network: Optional[LaneletNetwork]):
        self.dt = dt
        self.prediction_horizon = prediction_horizon
        self.N = math.ceil(self.prediction_horizon / dt)
        self.lanelet_network: Optional[LaneletNetwork] = lanelet_network
        self.traj_data_predicted: TrajData = None
        self.predicted_scenario: Scenario = None

    @abc.abstractmethod
    def predict(self, traj_data: TrajData, length: float, width: float, init_time: int=-1) -> CollisionChecker:
        pass

    @staticmethod
    def _harmonize_dt_and_horizon(dt, t_h_desired):
        return int(round(t_h_desired / dt)) * dt


class EgoPlannerNotFoundError(RuntimeError):
    def __init__(self, text="Ego planner has no valid trajectory found!",
                 node: Optional[Union["LongitudinalNode","ConcretizedNode"]]=None):
        self.node = node
        super().__init__(text)