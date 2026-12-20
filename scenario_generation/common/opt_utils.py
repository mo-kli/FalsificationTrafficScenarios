import numpy as np


class Constraints:
    def __init__(self, x_target: np.ndarray, x_min: np.ndarray, x_max: np.ndarray):
        self.d_target = x_target
        self.x_min = x_min
        self.x_max = x_max

    @property
    def n_steps(self):
        return self.d_target.size