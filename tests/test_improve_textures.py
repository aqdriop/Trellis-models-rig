"""Pruebas de orquestación CPU para la fase Blender de texturizado."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.improve_textures import TextureImprovementError, improve_textures


class ImproveTexturesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "person.glb"
        self.front = self.root / "person.png"
        self.left = self.root / "person__left.png"
        self.model.write_bytes(b"GLB source kept byte-for-byte")
        self.front.write_bytes(b"image source")
        self.left.write_bytes(b"side source")
        self.output = self.root / "results"
        self.work = self.root / "local-work"

    def test_original_mode_copies_the_existing_model_without_blender(self):
        with mock.patch("scripts.improve_textures.subprocess.run") as run:
            archive, manifest = improve_textures(
                self.model, self.output, mode="original", work_root=self.work
            )
        run.assert_not_called()
        self.assertTrue(archive.is_file())
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual((self.output / "person_original.glb").read_bytes(), self.model.read_bytes())
        with zipfile.ZipFile(archive) as zipped:
            self.assertIn("person_original.glb", zipped.namelist())

    def test_hybrid_runs_external_blender_cpu_and_stores_comparison_previews(self):
        def fake_run(command, *, cwd, env, capture_output, text, errors, timeout, check):
            output = Path(command[command.index("--output") + 1])
            summary = Path(command[command.index("--summary") + 1])
            before = Path(command[command.index("--before-preview") + 1])
            after = Path(command[command.index("--after-preview") + 1])
            comparison = Path(command[command.index("--comparison-preview") + 1])
            output.write_bytes(b"validated output")
            summary.write_text(json.dumps({
                "status": "ok",
                "reimported_after": {"bone_count": 52, "weights_normalized": True},
            }), encoding="utf-8")
            for path in (before, after, comparison):
                path.write_bytes(b"png preview")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertIn("--background", command)
            self.assertIn("--mode", command)
            self.assertIn("hybrid", command)
            self.assertIn("--resolution", command)
            self.assertIn("4096", command)
            return SimpleNamespace(returncode=0, stdout="TEXTURE_PROJECTION_OK", stderr="")

        with mock.patch("scripts.improve_textures.subprocess.run", side_effect=fake_run) as run:
            archive, manifest = improve_textures(
                self.model,
                self.output,
                mode="hybrid",
                image_path=self.front,
                resolution=4096,
                front_axis="-Y",
                work_root=self.work,
            )
        self.assertTrue(archive.is_file())
        self.assertEqual(run.call_count, 1)
        self.assertEqual(manifest["status"], "ok")
        self.assertFalse(manifest["TRELLIS_loaded"])
        self.assertEqual(manifest["render_device"], "CPU")
        self.assertEqual((self.output / "person_hybrid.glb").read_bytes(), b"validated output")
        self.assertTrue((self.output / "person_hybrid_comparison.png").is_file())

    def test_multiview_requires_unique_supported_labels_and_stores_extra_views(self):
        def fake_run(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            summary = Path(command[command.index("--summary") + 1])
            output.write_bytes(b"multiview")
            summary.write_text(json.dumps({"status": "ok", "reimported_after": {"bone_count": 0}}), encoding="utf-8")
            for flag in ("--before-preview", "--after-preview", "--comparison-preview"):
                Path(command[command.index(flag) + 1]).write_bytes(b"png")
            self.assertIn(f"left={self.left}", command)
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch("scripts.improve_textures.subprocess.run", side_effect=fake_run):
            _archive, manifest = improve_textures(
                self.model,
                self.output,
                mode="multiview",
                image_path=self.front,
                views=[("left", self.left)],
                resolution=2048,
                work_root=self.work,
                create_archive=False,
            )
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["additional_views"], [{"label": "left", "image": self.left.name}])
        self.assertFalse((self.root / "results.zip").exists())

    def test_failed_blender_phase_keeps_original_and_persists_diagnostics(self):
        def fake_run(command, **kwargs):
            return SimpleNamespace(returncode=1, stdout="bake failed", stderr="stack trace")

        with mock.patch("scripts.improve_textures.subprocess.run", side_effect=fake_run):
            with self.assertRaisesRegex(TextureImprovementError, "original queda intacto"):
                improve_textures(
                    self.model,
                    self.output,
                    mode="hybrid",
                    image_path=self.front,
                    work_root=self.work,
                )
        self.assertEqual(self.model.read_bytes(), b"GLB source kept byte-for-byte")
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")
        self.assertTrue((self.output / "person_hybrid_blender.log").is_file())
        self.assertTrue((self.root / "results.zip").is_file())
        self.assertFalse((self.output / "person_hybrid.glb").exists())

    def test_rejects_invalid_resolution_or_missing_image_before_launching_blender(self):
        with mock.patch("scripts.improve_textures.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "resolution"):
                improve_textures(self.model, self.output, mode="hybrid", image_path=self.front, resolution=512)
            with self.assertRaisesRegex(ValueError, "exactamente una"):
                improve_textures(
                    self.model, self.output, mode="hybrid", image_path=self.front,
                    views=[("left", self.left)],
                )
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
