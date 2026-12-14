import math
import unittest
from benchmark import contrast, load_data


class BenchmarkTests(unittest.TestCase):
    def test_hand_calculated_contrast(self):
        result = contrast([2, 4, 6], [1, 2, 3])
        self.assertEqual(result["estimate"], 2)
        self.assertAlmostEqual(result["standard_error"], math.sqrt(5/3))

    def test_translation_invariance(self):
        first = contrast([2, 4, 6], [1, 2, 3])
        second = contrast([102, 104, 106], [101, 102, 103])
        self.assertEqual(first, second)

    def test_arm_reversal(self):
        first = contrast([2, 4, 6], [1, 2, 3])
        second = contrast([1, 2, 3], [2, 4, 6])
        self.assertEqual(first["estimate"], -second["estimate"])
        self.assertAlmostEqual(first["ci95_low"], -second["ci95_high"])

    def test_invalid_outcomes(self):
        for t, c in [([1], [1, 2]), ([float("nan"), 2], [1, 2])]:
            with self.assertRaises(ValueError):
                contrast(t, c)

    def test_rejects_wrong_dataset(self):
        with self.assertRaises(ValueError):
            load_data(b"age,income\n20,100\n")


if __name__ == "__main__":
    unittest.main()
