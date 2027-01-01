"""Pruebas simuladas del rigging independiente (sin TRELLIS, Blender ni GPU)."""

import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import scripts.rig_model_colab as runner


class IndependentRigCellTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.glb = self.root / "personaje.glb"
        self.glb.write_bytes(b"source glb")
        self.fbx = self.root / "robot.fbx"
        self.fbx.write_bytes(b"source fbx")
        self.output = self.root / "results"

    def test_module_has_no_trellis_runtime_import(self):
        tree = ast.parse(Path(runner.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertFalse(any(name == "trellis" or name.startswith("trellis.") for name in imported))
        self.assertIn("rigging", imported)

    def test_rigs_glb_and_fbx_then_exports_roblox_profile_outputs(self):
        rig_calls = []
        export_calls = []

        def fake_rig(source, destination, **kwargs):
            rig_calls.append((Path(source), Path(destination), kwargs))
            Path(destination).write_bytes(b"rigged glb")
            return Path(destination)

        def fake_export(source, destination, **kwargs):
            export_calls.append((Path(source), Path(destination), kwargs))
            Path(destination).write_bytes(b"rigged fbx")
            return Path(destination)

        summary = {
            "bone_count": 1,
            "weighted_bone_count": 1,
            "weighted_bones": ["root"],
            "unweighted_bones": [],
            "unweighted_hand_or_digit_bones": [],
            "vertex_count": 3,
            "weighted_vertex_count": 3,
            "zero_weight_vertex_count": 0,
            "uv_primitive_count": 1,
            "texture_count": 0,
            "image_count": 0,
            "all_vertices_weighted": True,
        }
        with mock.patch.object(runner, "summarize_rigged_glb", return_value=summary):
            with mock.patch.object(runner, "auto_rig_glb", side_effect=fake_rig):
                with mock.patch.object(runner, "export_fbx", side_effect=fake_export):
                    archive, manifest = runner.rig_batch(
                        [self.glb, self.fbx],
                        self.output,
                        profile="roblox",
                        smooth_normals=True,
                        target_height=5.5,
                        decimate_ratio=0.9,
                    )

        self.assertEqual(len(rig_calls), 2)
        self.assertEqual([call[0].suffix for call in rig_calls], [".glb", ".fbx"])
        self.assertTrue(all(call[2]["keep_work"] is False for call in rig_calls))
        self.assertEqual(len(export_calls), 2)
        for _source, _destination, options in export_calls:
            self.assertEqual(options["profile"], "roblox")
            self.assertTrue(options["smooth_normals"])
            self.assertEqual(options["target_height"], 5.5)
            self.assertEqual(options["decimate_ratio"], 0.9)
        self.assertTrue(archive.is_file())
        self.assertIn("no hay conversión", manifest["skeleton_note"])
        with zipfile.ZipFile(archive) as zipped:
            self.assertIn("01_personaje_rigged.glb", zipped.namelist())
            self.assertIn("01_personaje_rigged.fbx", zipped.namelist())
            self.assertIn("02_robot_rigged.glb", zipped.namelist())
            stored_manifest = json.loads(zipped.read("manifest.json"))
        self.assertEqual(len(stored_manifest["items"]), 2)
        self.assertTrue(all(item["rigging_status"].startswith("ok:") for item in stored_manifest["items"]))

    def test_failed_unirig_is_recorded_without_creating_approximate_rig(self):
        def fail(*args, **kwargs):
            raise RuntimeError("checkpoint ausente")

        with mock.patch.object(runner, "auto_rig_glb", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "no riggeó ningún modelo"):
                runner.rig_batch([self.glb], self.output)
        manifest_path = self.output / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        item = json.loads(manifest_path.read_text(encoding="utf-8"))["items"][0]
        self.assertIn("checkpoint ausente", item["rigging_status"])
        self.assertEqual(item["files"], [])
        self.assertFalse(list(self.output.glob("*_rigged.glb")))

    def test_rejects_unsupported_input_extension(self):
        obj = self.root / "mesh.obj"
        obj.write_text("o mesh\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "GLB o FBX"):
            runner.rig_batch([obj], self.output)


if __name__ == "__main__":
    unittest.main()
