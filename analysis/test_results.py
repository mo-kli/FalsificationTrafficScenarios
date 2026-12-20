import unittest
from compare import compare


class ArchiveTests(unittest.TestCase):
    def test_published_statistics(self):
        rows = list(compare())
        self.assertEqual(len(rows), 28)
        mismatches = {key for key, actual, paper in rows if actual != paper}
        self.assertEqual(mismatches, {
            ("search", letter, c) for letter in "BF" for c in ("1.2", "1.5", "1.8")
        } | {("baseline", "A", "1.5"), ("baseline", "F", "1.5")})
        reference = {key: paper for key, _, paper in rows}
        for (method, letter, c), actual, _ in rows:
            if method == "search":
                other = {"B": "F", "F": "B"}.get(letter, letter)
                self.assertEqual(actual, reference[method, other, c])
