"""Small analytic checks that do not require the reference checkout."""
import unittest
import networkx as nx

from scenario_generation.scenario_sampling.constraint_system import (
    ConstraintSystem, ConstraintFuncType, ConstraintTypeExt,
)


class BoundsTests(unittest.TestCase):
    def setUp(self):
        self.kind = ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION
        graph = nx.MultiDiGraph()
        # Parallel constraints with different weights. 2 <= x2 - x1 <= 3.
        for u, v, weight in [(1, 2, 5.), (1, 2, 3.), (2, 1, -2.)]:
            graph.add_edge(u, v, ub=weight, func_type=ConstraintFuncType.LINEAR)
        self.system = object.__new__(ConstraintSystem)
        previous = self.system.constraint_graphs
        self.addCleanup(setattr, self.system, "constraint_graphs", previous)
        self.system.constraint_graphs = {0: {self.kind: graph}}

    def solve(self, lower, upper):
        return self.system.get_minimal_actor_bounds(
            0, {self.kind: {1: (1., 4.), 2: (lower, upper), 3: (-2., 2.)}}
        )

    def test_tightening_and_independent_actor(self):
        results = self.solve(6., 12.)[self.kind]
        self.assertEqual([(i.start, i.end) for i in results.values()],
                         [(3., 4.), (6., 7.), (-2., 2.)])

    def test_feasibility_boundary_and_repeated_calls(self):
        self.assertIsNone(self.solve(7. + 1e-12, 12.))
        results = self.solve(7., 7.)[self.kind]
        self.assertEqual((results[1].start, results[1].end), (4., 4.))
        self.assertIsNone(self.solve(0., 3. - 1e-12))
        self.assertEqual(self.solve(0., 12.)[self.kind][2].start, 3.)


if __name__ == "__main__":
    unittest.main()
