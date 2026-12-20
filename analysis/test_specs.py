"""Audit the archived ego roles and lane transitions without simulation."""
import json
from pathlib import Path
import unittest


class SpecificationTests(unittest.TestCase):
    def test_lane_roles(self):
        base = Path(__file__).resolve().parents[1]
        folder = base / "scripts/scenario_sampling/specifications"
        # Ego ID, lanes in first and last scene ordered by vehicle ID.
        cases = {
            "merging_crash_from_behind2": (1, "110", "111"),
            "merging_crash_from_behind2_3v": (1, "1102", "1112"),
            "merging_crash_from_behind_3v": (1, "1102", "1112"),
            "appendix_c": (3, "1102", "1112"),
            "onramp_merging_frontal_crash": (3, "110", "111"),
            "common_lane_change": (3, "022", "121"),
            "cutting_into_ego_lane": (3, "221", "122"),
            "cutting_double_into_ego_lane": (3, "201", "111"),
        }
        for name, (ego, first, last) in cases.items():
            with self.subTest(name=name):
                path, = folder.glob("*/" + name + ".json")
                data = json.loads(path.read_text())
                self.assertTrue((base / data["map_file"]).is_file())
                self.assertTrue((base / data["config_path"].replace(".", "/")).with_suffix(".py").is_file())
                spec = data["specification"]
                self.assertEqual([a["id"] for a in spec["actors"] if a.get("ego_actor")], [ego])
                for scene, lanes in zip((spec["scenes"][0], spec["scenes"][-1]), (first, last)):
                    pred, = [p for p in scene["predicates"] if p["type"] == "InLanelets"]
                    actual = "".join(str(pred["value"][str(a["id"])][1]) for a in spec["actors"])
                    self.assertEqual(actual, lanes)
