"""Analytic checks for the installed tiv_reach extension."""

import unittest

from tiv_reach import Polyhedron2VRep, create_reach_u


class ReachTests(unittest.TestCase):
    def setUp(self):
        self.states = Polyhedron2VRep([[10, 2], [12, 2], [12, 4], [10, 4]])

    def assert_bounds(self, poly, expected):
        actual = poly.min_x(), poly.max_x(), poly.min_y(), poly.max_y()
        for value, bound in zip(actual, expected):
            self.assertAlmostEqual(value, bound)

    def test_forward(self):
        self.states.linear_reach(0.5)
        self.assert_bounds(self.states, (11, 14, 2, 4))

    def test_backward(self):
        self.states.linear_reach(-0.5)
        self.assert_bounds(self.states, (8, 11, 2, 4))

    def test_input(self):
        # Constant acceleration at each limit gives dx = a*t²/2 and dv = a*t.
        self.assert_bounds(create_reach_u(0.5, -4, 2), (-0.5, 0.25, -2, 1))


if __name__ == "__main__":
    unittest.main()
