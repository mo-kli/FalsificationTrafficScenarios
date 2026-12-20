from typing import Dict
import numpy as np

from commonroad_rp.parameter import SamplingSet, TimeSampling, PositionSampling, VelocitySampling
from config_scenario_generation.scenario_sampling.tiv_experiment_config import TivConf
from motion_planners.reactive_planner.reactive_planner_wrapper import ConstantVelocityPredictor


class DefSamplingSet(SamplingSet):
    def __init__(self, dt, horizon, min_dt: int):
        sampling_level = 2
        t_samples = TimeSampling(min_dt * dt, horizon, sampling_level, dt)
        # t_samples._db = [[t_samples._db[0][0]]]*sampling_level
        d_samples = PositionSampling(0.0, 3.4, sampling_level)
        v_samples = VelocitySampling(0., 15.0, sampling_level)
        super(DefSamplingSet, self).__init__(t_samples, d_samples, v_samples)


class Config(TivConf):
    ego_planner_kwargs = {
        "t_h": TivConf.dt * round(3.5 / TivConf.dt),
        "dt": TivConf.dt,
        "v_desired": 15,  # m/s
        "sampling_set": DefSamplingSet(TivConf.dt, TivConf.dt * round(3.5 / TivConf.dt), min_dt=2)
    }
    predictor_kwargs: Dict[str, any] = {
        "max_lateral_deviation": 2.5
    }