"""Compare time-domain candidate filtering and samples against the Python loop."""
from copy import deepcopy
import unittest

import numpy as np
from commonroad_rp import reactive_planner as rp


def candidates(planner, speed):
    result = []
    for duration in (2., 4.):
        for target in (speed, speed + 1., speed + 30.):
            lon = rp.QuarticTrajectory(0, duration, np.array([20., speed, 0.]),
                                       np.array([target, 0.]))
            for offset, rate, goal in [(0., 0., 0.), (.1, 0., .1), (-.3, .05, .6),
                                       (.4, -.2, -1.5), (0., 2., 4.)]:
                lat = rp.QuinticTrajectory(0, duration, np.array([offset, rate, 0.]),
                                           np.array([goal, 0., 0.]))
                result.append(rp.TrajectorySample(planner.horizon, planner.dT, lon, lat))
    return result


class KinematicsParity(unittest.TestCase):
    def test_candidates(self):
        self.assertFalse(rp._LOW_VEL_MODE)
        planner = rp.ReactivePlanner(.2, 4., 20)
        planner._DEBUG = False
        for heading, bend in [(0., 0.), (1.2, .002), (3.08, .003), (-3.08, -.003)]:
            angles = heading + bend * np.arange(250)
            planner.set_reference_path(np.cumsum(np.column_stack(
                (np.cos(angles), np.sin(angles))), axis=0))
            for speed in (0., .0009, .001, .0011, .0049, .005, .0051, 2., 14., 28.):
                with self.subTest(heading=heading, speed=speed):
                    batch = candidates(planner, speed)
                    reference = deepcopy(batch)
                    expected = planner._check_distance_kinematics(reference)
                    actual = planner.check_kinematics(batch)
                    self.assertEqual([batch.index(t) for t in actual],
                                     [reference.index(t) for t in expected])
                    self.assertLess(len(actual), len(batch))
                    if heading == 0.:
                        self.assertTrue(actual)
                    for got, want in zip(actual, expected):
                        for frame, fields in [
                            ('cartesian', 'x y theta v a kappa kappa_dot'),
                            ('curvilinear', 's d theta d_dot d_ddot s_dot s_ddot'),
                        ]:
                            self.assertEqual(getattr(got, frame)._current_time_step,
                                             getattr(want, frame)._current_time_step)
                            for field in fields.split():
                                np.testing.assert_allclose(
                                    getattr(getattr(got, frame), field),
                                    getattr(getattr(want, frame), field),
                                    rtol=0., atol=1e-10, equal_nan=False,
                                    err_msg=f'{frame}.{field}')


if __name__ == '__main__':
    unittest.main()
