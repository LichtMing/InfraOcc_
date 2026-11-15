"""Geometric regression checks for the missing reanchoring helpers."""
import unittest
import numpy as np
from tools.infraocc.common import build_ego_frame_reanchor_matrix as matrix
from tools.infraocc.common import warp_semantics_by_reanchor as warp


class ReanchorTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((5, 5, 3), 17, dtype=np.uint8)
        self.grid[3, 2, 1] = 4
        self.bounds = (-2.5, -2.5, -1.5, 2.5, 2.5, 1.5)

    def test_identity_keeps_labels_and_does_not_alias(self):
        result = warp(self.grid, self.bounds, matrix())
        np.testing.assert_array_equal(result, self.grid)
        self.assertFalse(np.shares_memory(result, self.grid))

    def test_new_origin_one_voxel_forward_moves_object_backward(self):
        result = warp(self.grid, self.bounds, matrix((1, 0, 0)))
        self.assertEqual(result[2, 2, 1], 4)
        self.assertEqual(np.count_nonzero(result != 17), 1)
        self.assertTrue((result[-1] == 17).all())

    def test_quarter_turn_and_inverse_preserve_label(self):
        forward = warp(self.grid, self.bounds, matrix(yaw_deg=90))
        self.assertEqual(forward[2, 1, 1], 4)
        restored = warp(forward, self.bounds, matrix(yaw_deg=-90))
        np.testing.assert_array_equal(restored, self.grid)

    def test_invalid_transform_is_rejected(self):
        bad = matrix()
        bad[3, 0] = 1
        with self.assertRaises(ValueError):
            warp(self.grid, self.bounds, bad)


if __name__ == '__main__':
    unittest.main()
