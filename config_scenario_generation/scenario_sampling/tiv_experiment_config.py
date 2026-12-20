from typing import Dict

import numpy as np
from motion_planners.reactive_planner.reactive_planner_wrapper import ReactivePlannerSampler, ConstantVelocityPredictor
from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase


class TivConf(ScenarioSamplingParamsBase):
    scenario_path = 'scripts/scenario_synthesis/DEU_Highway-2_1_T-1.xml'
    # paths = [(47240,47246)]  # DEU_Gar-1_1_T-1
    paths = [(34782, 34782), (34784, 34784)]  # DEU_Muc-4_1_T-1/


    ### general ###
    verbose = False
    plot_debug = False
    # intersection_mode = True # ignores isOnLane's longitudinal constraints

    ### plotting ###
    d_steps = 2

    ### scenario options ###############################
    t_f = 35
    dt = 10.0/t_f
    dt_reach = dt

    MIN_MODE_DURATION = 0.5
    MIN_LC_DURATION = 1.5
    CONT_LANE_CHANGE = True

    ## vehicle dynamics
    length = 5.
    width = 2.
    a_min = -4.
    a_max = 2  # 9.81
    a_max_total = 8  # 9.81 #9.81
    # vehicle max lateral velocity (m/s)
    v_max = 100 / 3.6
    lat_v_max = 5.0

    # longitudinal_planning
    sys_lon_nx = 2
    min_dist_long = 3
    nx = 2
    # j_min = -12
    # j_max = 12
    j_min = -0.15e4
    j_max = 0.15e3
    v_min = 0
    v_max = 20
    s_bounds = [0, 200]  # width of initial s interval

    long_lane_overlap = 20  # longitudinal overlap to preceding lane for lower bound of long. constraint
    intersection_overlap = 10

    # predicate parameters
    t_react = 0.2  # reaction time vehicle (for safe distance)

    # lateral planning
    lat_j_max = 0.15
    sys_lat_nx = 3
    sys_lat_nu = 1
    Q = np.diag([10, 2, 1])
    # Q = np.diag([0.05, 0.1, 40, 20])
    R = np.diag([1]) #1000

    ### lane options ##############################################
    reference_resampling = 1.0  # resampling center line of lanes
    lane_width = 3.5

    ### Criticality Critertion ####################################
    t0_criticality = 1.75

    #### other ##########################################
    LANE_CHANGE_ID = 100  # automatically generated lane change modes start with

    #### derived values ##########################################
    ds = 0.5

    #### system under test ##########################################
    use_ego_planner = True
    debug_planner = False
    debug_videos_planning_cycles = False
    debug_videos_planning_failures = False
    ego_vehicle_planner = ReactivePlannerSampler
    # ego_planner_kwargs = {
    #     "t_h": dt * round(3.5/dt),
    #     "dt": dt,
    #     "v_desired": 18,  # m/s
    #     "min_dt_sample": 2
    # }
    predictor: "Predictor" = ConstantVelocityPredictor
    predictor_kwargs: Dict[str, any] = {
        "max_lateral_deviation": 2
    }