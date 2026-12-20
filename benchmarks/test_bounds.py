"""Compare actor bounds with an unmodified checkout specified by TIV_BASE."""
import importlib.util
import os
from pathlib import Path
import random
import unittest

from scenario_generation.experiment import build
from scenario_generation.scenario_sampling.constraint_system import ConstraintSystem, ConstraintTypeExt

POSITION = ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION
VELOCITY = ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY


def cases(actors, rng):
    broad = {POSITION: {a: [-500., 500.] for a in actors},
             VELOCITY: {a: [0., 60.] for a in actors}}
    yield broad
    for _ in range(50):
        for kind, scale in [(POSITION, 100.), (VELOCITY, 30.)]:
            actor = rng.choice(actors)
            center = rng.uniform(0., scale)
            for width in (0., 1e-12, 1e-8):
                yield {**broad, kind: {**broad[kind], actor: [center, center + width]}}
            for width in (0.01, scale):
                lower = {a: rng.uniform(0., scale) for a in actors}
                yield {**broad, kind: {a: [x, x + width] for a, x in lower.items()}}


@unittest.skipUnless(os.environ.get("TIV_BASE"), "set TIV_BASE to the reference checkout")
class BoundsTest(unittest.TestCase):
    def test_bounds(self):
        base = Path(os.environ["TIV_BASE"])
        reference_file = base / "scenario_generation/scenario_sampling/constraint_system.py"
        spec = importlib.util.spec_from_file_location("original_bounds", reference_file)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        rng = random.Random(0)
        for letter in ("F", "B"):
            original.ConstraintSystem.get_graph_view_gt.cache_clear()
            template = build(letter).scenario_template
            sequence = tuple(next(iter(template.get_all_scene_sequences())))
            reference = original.ConstraintSystem(template, sequence)
            candidate = ConstraintSystem(template, sequence)
            feasible = set()
            count = 0
            for scene in sequence:
                for inputs in cases(list(template.actors), rng):
                    expected = reference.get_minimal_actor_bounds(scene, inputs)
                    actual = candidate.get_minimal_actor_bounds(scene, inputs)
                    count += 1
                    feasible.add(expected is not None)
                    context = (letter, scene, inputs)
                    self.assertEqual(expected is None, actual is None, context)
                    if expected is None:
                        continue
                    self.assertEqual(expected.keys(), actual.keys())
                    for kind, bounds in expected.items():
                        self.assertEqual(bounds.keys(), actual[kind].keys())
                        for actor, interval in bounds.items():
                            result = actual[kind][actor]
                            self.assertAlmostEqual(interval.start, result.start, delta=1e-10, msg=context)
                            self.assertAlmostEqual(interval.end, result.end, delta=1e-10, msg=context)
            print(letter, count, "cases")
            self.assertEqual(feasible, {True, False})


if __name__ == "__main__":
    unittest.main()
