"""Negative controls for the native comparison. All run without a GPU or a model."""
import unittest
import torch

from compare_native import compare_rows


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.rows = torch.tensor([[2., 3.], [1., -1.], [0., 1.]], dtype=torch.bfloat16)
        self.types = torch.tensor([0, 1, 2])

    def compare(self, rows):
        return compare_rows(rows.view(torch.int16).numpy().tobytes(), self.rows, self.types, 1)

    def test_exact(self):
        self.assertEqual(self.compare(self.rows)["outside_tolerance"], 0)

    def test_corrupt_rows(self):
        rows = self.rows.clone()
        rows[1, 0] = -1
        self.assertEqual(self.compare(rows)["outside_tolerance"], 1)
        rows[0, 1] = -3
        with self.assertRaisesRegex(ValueError, "delimiter"):
            self.compare(rows)

    def test_nonfinite_and_short(self):
        rows = self.rows.clone()
        rows[1, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.compare(rows)
        with self.assertRaisesRegex(ValueError, "length"):
            self.compare(rows[:1])
