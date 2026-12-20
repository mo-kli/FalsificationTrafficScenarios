__author__ = "Christian Pek"
__copyright__ = "TUM Cyber-Physical Systems Group"
__credits__ = ["BMW Group CAR@TUM, interACT"]
__version__ = "0.5"
__maintainer__ = "Christian Pek"
__email__ = "Christian.Pek@tum.de"
__status__ = "Beta"

from abc import ABC, abstractmethod

import numpy as np

import commonroad_rp.trajectories


class CostFunction(ABC):
    """
    Abstract base class for new cost functions
    """

    def __init__(self):
        pass

    @abstractmethod
    def evaluate(self, trajectory: commonroad_rp.trajectories.TrajectorySample) -> float:
        """
        Computes the costs of a given trajectory sample
        :param trajectory: The trajectory sample for the cost computation
        :return: The cost of the given trajectory sample
        """
        pass


class DefaultCostFunction(CostFunction):
    """
    Default cost function for comfort driving
    """

    def __init__(self, desired_speed, desired_d):
        super(DefaultCostFunction, self).__init__()
        self.desired_speed = desired_speed
        self.desired_d = desired_d

    def evaluate(self, trajectory: commonroad_rp.trajectories.TrajectorySample):
        # acceleration costs
        costs = 25 * np.sum(np.square(trajectory.cartesian.a))
        # velocity costs
        costs += 5 * np.sum(np.square((trajectory.cartesian.v - self.desired_speed))) + \
                 (20 * (trajectory.cartesian.v[-1] - self.desired_speed) ** 2) + \
                 (50 * (trajectory.cartesian.v[int(len(trajectory.cartesian.v) / 2)] - self.desired_speed) ** 2)
        # cost_v = costs + 0.0000001

        # distance costs
        costs += 200 * np.sum(np.square(self.desired_d - trajectory.curvilinear.d)) \
              + 200 * (self.desired_d - trajectory.curvilinear.d[-1]) ** 2
        # cost_d = costs - cost_v
        # orientation costs
        costs += 100 * np.sum((np.abs(trajectory.curvilinear.theta)) ** 2) + (
                500 * trajectory.curvilinear.theta[-1]) ** 2
        # print(f"COST {cost_v:.4f}, {cost_d:.4f}, {costs - cost_v:.4f}")
        return costs


class DefaultCostFunctionFailSafe(CostFunction):
    """
    Default cost function for fail-safe trajectory planning
    """

    def __init__(self):
        super(DefaultCostFunctionFailSafe, self).__init__()

    def evaluate(self, trajectory: commonroad_rp.trajectories.TrajectorySample):
        # acceleration costs
        costs = np.sum((1 * trajectory.cartesian.a) ** 2)
        # distance costs
        costs += np.sum((0.25 * trajectory.curvilinear.d) ** 2) + (20 * trajectory.curvilinear.d[-1]) ** 2
        # orientation costs
        costs += np.sum((0.25 * np.abs(trajectory.curvilinear.theta)) ** 2) + (
                5 * (np.abs(trajectory.curvilinear.theta[-1]))) ** 2

        return costs
