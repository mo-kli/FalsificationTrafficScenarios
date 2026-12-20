import numpy as np
import scipy.stats
from matplotlib import pyplot as plt
from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase


class DoubleIntegratorOrder2:
    def __init__(self, dt, a_min, a_max):
        self.dt = dt
        self.dt2 = 0.5 * dt**2
        self.a_min = a_min
        self.a_max = a_max

    @classmethod
    def from_config(cls, config: ScenarioParamsBase):
        return cls(config.dt, config.a_min, config.a_max)

    def integrate_forward(self, x0, x1, a):
        return np.array([x0 + self.dt * x1 + self.dt2 * a,
                         x1 + self.dt * a])

    def integrate_backward(self, x0, x1, a):
        """Implements trapezoidal integration (preserves time-reversal symmetry)"""
        x1_prev = x1 - self.dt * a
        return np.array([x0 - self.dt * x1_prev - self.dt2 * a,
                         x1_prev])


class UnderApproxSampler:
    def __init__(self, tolerance: float):
        assert 0 < tolerance <= 1e-1
        self.tol = tolerance

    def __call__(self, a: float, b: float):
        a = min(b, a + self.tol)
        b = max(a, b - self.tol)
        return np.random.uniform(a, b)


class GaussianSampler(UnderApproxSampler):
    def __init__(self, tolerance: float, mean: float, mean_bias: float=0.5, sigma_rel: float=0.25):
        super().__init__(tolerance)
        self.mean = mean
        self.mean_bias = mean_bias
        self.sigma_rel = sigma_rel

    def __call__(self, a: float, b: float, prev=None):
        prev=0
        assert prev is not None
        a = min(b+1e-10, a + self.tol)
        b = max(a, b - self.tol)
        mu = prev * (1-self.mean_bias) + self.mean * self.mean_bias
        sigma = (b-a) * self.sigma_rel
        if np.isclose(a,b):
            return (a+b)*0.5
        elif prev < a or prev > b or sigma < 0.05:
            val = np.random.uniform(a, b)
        else:
            val = scipy.stats.truncnorm.rvs((a - mu) / sigma, (b - mu) / sigma,
                                            loc=prev, scale=sigma)

            # sample = scipy.stats.truncnorm.rvs(
            #     (a - mu) / sigma, (b - mu) / sigma, loc=prev, scale=sigma, size=1000)
            # plt.figure()
            # plt.hist(sample)
            # plt.title(f"{a}, {b}")
            # plt.show(block=True)

        # print(a, b, val)

        return val