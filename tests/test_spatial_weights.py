"""Pruebas CPU de interpolación y límites de correspondencia geométrica."""

import unittest

from scripts.spatial_weights import blend_neighbor_weights, bone_influence_report, validate_correspondence


class SpatialWeightTests(unittest.TestCase):
    def test_rejects_mismatched_meshes_before_any_weight_transfer(self):
        report = validate_correspondence([0.0, 0.01, 0.02, 0.025], model_scale=1.0, max_distance_ratio=0.04)
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["coverage_at_threshold"], 1.0)
        with self.assertRaisesRegex(ValueError, "Correspondencia geométrica insuficiente"):
            validate_correspondence([0.0, 0.01, 0.06, 0.08], model_scale=1.0, max_distance_ratio=0.04)

    def test_interpolates_nearby_weights_and_normalizes_to_four_influences(self):
        weights = blend_neighbor_weights([
            (0.1, {"wrist": 0.8, "index1": 0.2}),
            (0.2, {"wrist": 0.2, "index1": 0.8}),
            (0.3, {"middle1": 1.0}),
            (0.4, {"thumb1": 1.0}),
            (0.5, {"unused": 1.0}),
        ])
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertNotIn("unused", weights)
        exact = blend_neighbor_weights([
            (0.0, {"wrist": 1.0}),
            (0.2, {"index1": 1.0}),
        ])
        self.assertEqual(exact, {"wrist": 1.0})

    def test_reports_unweighted_fingers_without_claiming_individual_animation(self):
        report = bone_influence_report(
            ["root", "left_hand", "left_index1", "left_thumb1"],
            ["root", "left_hand"],
        )
        self.assertEqual(report["unweighted_bones"], ["left_index1", "left_thumb1"])
        self.assertEqual(report["unweighted_hand_or_digit_bones"], ["left_index1", "left_thumb1"])


if __name__ == "__main__":
    unittest.main()
