import os
from typing import Dict, Type

import numpy as np
from cached_property import cached_property
from motion_planners.motion_planner import Planner

from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase
from scenario_generation.common.math import DoubleIntegratorOrder2, UnderApproxSampler, GaussianSampler
from scenario_generation.scenario_sampling.mcts.policy import UpdatePolicyMaxAvg, UpdatePolicy
from scenario_generation.scenario_sampling.metrics import TTC, Metric
from scenario_generation.scenario_sampling.util import SamplingDirection, ApplyConstraintsMode
from scenario_generation.mi_synthesis.lateral_solver import LateralOSQPSolver


class ScenarioSamplingParamsBase(ScenarioParamsBase):
    scenario_path = None
    _failure_vid_path = "failure_videos/"

    ## reachability analysis
    # consider / create point with minimal interval tolerance as points to mitigate problem with rounding errors
    point_interval_x = 1.5e-4
    point_interval_y = 1.5e-5
    # REDUCE/SIMPLIFY NUMBER OF REACHSET VERTICES
    # simplify if n_vertices > 30
    max_vertices = 25
    # try to ensure n_vertices >= min_vertices
    min_vertices = 10
    # max distance between simplified and original set
    max_delta_dist = 0.2

    # scenario constraints
    apply_constraints_mode = ApplyConstraintsMode.shortest_path

    ## MCTS sampling
    mcts_exploration_weight = 1.35
    criticality_metric: Metric = TTC()
    # apply progressive widening to the set of actions to account for continuous state spaces; otherwise:
    # discretize using discretization_levels
    mcts_use_pw = True
    mcts_pw_C = 0.4
    mcts_pw_alpha = 0.5

    discretization_levels = {
        "SamplingOrderNode": 10,
        "LongitudinalNode": 10
    }
    # min interval length for which discretization_levels are used
    discretization_interval_reduced = {
        "SamplingOrderNode": 10.0,
        "LongitudinalNode": 1.0
    }
    discretization_interval_single = {
        "SamplingOrderNode": 1.5,
        "LongitudinalNode": 0.3
    }

    Q_update_policy: UpdatePolicy = UpdatePolicyMaxAvg(w_max=0.5, w_avg=0.5)
    logging_level = "WARNING"  # select DEBUG, INFO, WARNING, ERROR, CRITICAL
    trials = 3

    ## metrics
    d_lane = 2.8

    ## motion planners
    acc_t_react = 0.1
    acc_ves_des = 20.0

    ## scenarios samplers
    sampling_direction = SamplingDirection.FORWARD
    scene_duration_sampler = np.random.randint
    sampling_order_sampler = np.random.shuffle
    lateral_sampler = LateralOSQPSolver(build=False)
    # use UnderApproxSampler to not sample from the bounds, because this will cause problems with rounding errors
    # -> trajectory might leave the set
    long_sampler = GaussianSampler(tolerance=1e-2, mean=0.0, sigma_rel=0.3)
    init_pos_sampler = UnderApproxSampler(tolerance=1e-4)
    init_vel_sampler = UnderApproxSampler(tolerance=1e-5)

    #### system under test ##########################################
    use_ego_planner = True  # let ego planner compute ego trajectories instead of long/lateral_sampler
    ego_vehicle_planner: Type["Planner"] = None
    debug_planner = False
    debug_videos_planning_cycles = False
    debug_videos_planning_failures = False
    ego_planner_kwargs: Dict[str, any] = None  # additional arguments for ego_vehicle_function
    predictor: "Predictor" = None
    predictor_kwargs: Dict[str, any] = None

    @property
    def failure_vid_path(self):
        return os.path.expanduser(self._failure_vid_path)

    @cached_property
    def integrator(self):
        return DoubleIntegratorOrder2(self.dt, self.a_min, self.a_max)
