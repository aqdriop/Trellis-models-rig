"""Pruebas CPU de opciones/cámara para texturizado; no importan Blender ni CUDA."""

import tempfile
import unittest
from pathlib import Path

from scripts.texture_projection import (
    axis_vector,
    choose_front_axis,
    choose_up_axis,
    classify_view_filename,
    projection_frame,
    validate_texture_options,
)
from scripts.spatial_weights import validate_vertex_weights


class TextureProjectionRulesTests(unittest.TestCase):
    def test_automatic_front_axis_matches_subject_silhouette_aspect(self):
        # X ofrece una vista frontal más ancha; Y ofrece la vista lateral estrecha.
        self.assertEqual(choose_front_axis((2.0, 0.6, 5.0), image_aspect=0.4, up_axis="+Z"), "+X")
        self.assertEqual(choose_front_axis((2.0, 0.6, 5.0), image_aspect=0.12, up_axis="+Z"), "+Y")
        self.assertEqual(choose_up_axis((2.0, 0.6, 5.0)), "+Z")

    def test_explicit_signed_axis_and_basis_validation(self):
        self.assertEqual(axis_vector("-Y"), (0.0, -1.0, 0.0))
        self.assertEqual(choose_front_axis((2.0, 0.6, 5.0), up_axis="+Z", requested="-X"), "-X")
        with self.assertRaisesRegex(ValueError, "no puede coincidir"):
            choose_front_axis((2.0, 0.6, 5.0), up_axis="+Z", requested="-Z")
        with self.assertRaisesRegex(ValueError, "Eje no válido"):
            axis_vector("forward")

    def test_camera_frame_fits_model_to_detected_foreground_without_stretching(self):
        frame = projection_frame(
            projected_width=2.0,
            projected_height=5.0,
            image_width=1000,
            image_height=2000,
            foreground_bbox=(0.2, 0.1, 0.8, 0.9),
        )
        self.assertAlmostEqual(frame["view_width"] / frame["view_height"], 0.5)
        self.assertAlmostEqual(frame["center_u"], 0.5)
        self.assertAlmostEqual(frame["center_v"], 0.5)
        self.assertGreater(frame["world_units_per_pixel"], 0)

    def test_mode_resolution_and_image_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "character.glb"
            front = root / "front.png"
            side = root / "character__left.png"
            model.write_bytes(b"glb")
            front.write_bytes(b"png")
            side.write_bytes(b"png")
            resolved, images = validate_texture_options(
                mode="multiview", resolution=4096, model_path=model, image_paths=[front, side]
            )
            self.assertEqual(resolved, model.resolve())
            self.assertEqual(images, [front.resolve(), side.resolve()])
            with self.assertRaisesRegex(ValueError, "1024, 2048 o 4096"):
                validate_texture_options(mode="hybrid", resolution=512, model_path=model, image_paths=[front])
            with self.assertRaisesRegex(ValueError, "exactamente una"):
                validate_texture_options(mode="hybrid", resolution=2048, model_path=model, image_paths=[front, side])
            with self.assertRaisesRegex(ValueError, "original no acepta"):
                validate_texture_options(mode="original", resolution=1024, model_path=model, image_paths=[front])

    def test_view_filename_labels_support_multiview_uploads(self):
        self.assertEqual(classify_view_filename("persona__front.png"), "front")
        self.assertEqual(classify_view_filename("persona-left.jpg"), "left")
        self.assertIsNone(classify_view_filename("persona.png"))

    def test_skin_weight_audit_checks_zero_sums_normalization_and_four_limit(self):
        ok = validate_vertex_weights([[0.6, 0.4], [1.0, 0.0, 0.0, 0.0]])
        self.assertTrue(ok["weights_valid"])
        self.assertEqual(ok["max_influences_observed"], 2)
        bad = validate_vertex_weights([[0.5], [], [0.2, 0.2, 0.2, 0.2, 0.2]])
        self.assertEqual(bad["zero_weight_vertex_count"], 1)
        self.assertEqual(bad["non_normalized_vertex_count"], 1)
        self.assertEqual(bad["over_limit_vertex_count"], 1)
        self.assertFalse(bad["weights_valid"])
        with self.assertRaisesRegex(ValueError, "negativo"):
            validate_vertex_weights([[1.1, -0.1]])


if __name__ == "__main__":
    unittest.main()
