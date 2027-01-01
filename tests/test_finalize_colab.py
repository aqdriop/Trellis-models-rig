"""Pruebas simuladas de persistencia y reanudación de fases posteriores a TRELLIS."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from scripts import finalize_colab


class FinalizeColabTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "run"
        self.output.mkdir()
        self.trellis = self.output / "01_model_trellis.glb"
        self.trellis.write_bytes(b"textured generated GLB")
        self.manifest = {
            "model": "microsoft/TRELLIS-image-large",
            "items": [{
                "input_name": "model.png",
                "seed": 7,
                "generation_status": "ok",
                "trellis_glb": self.trellis.name,
                "files": [self.trellis.name],
            }],
        }
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    @staticmethod
    def metrics():
        return {
            "bone_count": 52,
            "weighted_bone_count": 40,
            "vertex_count": 100,
            "weighted_vertex_count": 100,
            "zero_weight_vertex_count": 0,
            "uv_primitive_count": 1,
            "texture_count": 1,
            "unweighted_hand_or_digit_bones": ["left_index2"],
        }

    def test_runs_rig_then_export_as_separate_stages_and_persists_each_result(self):
        def fake_rig(source, destination, **kwargs):
            Path(destination).write_bytes(b"rigged GLB")
            return Path(destination)

        def fake_export(source, destination, **kwargs):
            Path(destination).write_bytes(b"validated FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "auto_rig_glb", side_effect=fake_rig) as rig:
            with mock.patch.object(finalize_colab, "_load_rig_report", return_value=self.metrics()):
                with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export) as export:
                    archive, result = finalize_colab.finalize_run(self.output, auto_rig=True, seed=7)
        rig.assert_called_once()
        export.assert_called_once()
        self.assertTrue((self.output / "01_model_rigged.glb").is_file())
        self.assertTrue((self.output / "01_model_rigged.fbx").is_file())
        item = result["items"][0]
        self.assertEqual(item["rigging_metrics"]["bone_count"], 52)
        self.assertEqual(item["rigging_metrics"]["zero_weight_vertex_count"], 0)
        self.assertIn("left_index2", item["hand_warning"])
        self.assertIn("completado", item["finalization_status"])
        with zipfile.ZipFile(archive) as zipped:
            stored = json.loads(zipped.read("manifest.json"))
            self.assertIn("01_model_rigged.glb", zipped.namelist())
            self.assertIn("01_model_rigged.fbx", zipped.namelist())
            self.assertEqual(stored["finalization"]["process_isolation"], "generation, UniRig y Blender son procesos separados")

    def test_resume_reuses_valid_rigged_glb_and_only_runs_pending_export(self):
        rigged = self.output / "01_model_rigged.glb"
        rigged.write_bytes(b"rigged GLB already completed")
        self.manifest["items"][0].update({
            "rigging_status": "ok: UniRig",
            "rigging_signature": {"auto_rig": True, "seed": 7},
            "files": [self.trellis.name, rigged.name],
        })
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

        def fake_export(source, destination, **kwargs):
            Path(destination).write_bytes(b"validated FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "_load_rig_report", return_value=self.metrics()):
            with mock.patch.object(finalize_colab, "auto_rig_glb") as rig:
                with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export) as export:
                    archive, result = finalize_colab.finalize_run(self.output, auto_rig=True, seed=7)
        rig.assert_not_called()
        export.assert_called_once()
        self.assertTrue(archive.is_file())
        self.assertTrue((self.output / "01_model_rigged.fbx").is_file())
        self.assertTrue(result["items"][0]["fbx_status"].startswith("ok:"))

    def test_resume_recovers_valid_rigged_glb_after_interruption_without_rerunning_unirig(self):
        rigged = self.output / "01_model_rigged.glb"
        rigged.write_bytes(b"completed rig, manifest update interrupted")
        self.manifest["items"][0]["files"].append(rigged.name)
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

        def fake_export(source, destination, **kwargs):
            Path(destination).write_bytes(b"validated FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "_load_rig_report", return_value=self.metrics()):
            with mock.patch.object(finalize_colab, "auto_rig_glb") as rig:
                with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export):
                    _archive, result = finalize_colab.finalize_run(self.output, auto_rig=True, seed=7)
        rig.assert_not_called()
        item = result["items"][0]
        self.assertIn("recuperado", item["rigging_status"])
        self.assertEqual(item["rigging_metrics"]["bone_count"], 52)
        self.assertIn("left_index2", item["hand_warning"])
        self.assertEqual(item["rigging_signature"], {"auto_rig": True, "seed": 7})

    def test_failed_rig_keeps_original_glb_and_exports_static_fbx(self):
        def fail_rig(*args, **kwargs):
            raise RuntimeError("checkpoint ausente")

        def fake_export(source, destination, **kwargs):
            Path(destination).write_bytes(b"static FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "auto_rig_glb", side_effect=fail_rig):
            with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export) as export:
                archive, result = finalize_colab.finalize_run(self.output, auto_rig=True, seed=7)
        self.assertEqual(export.call_args.args[0], self.trellis)
        self.assertTrue((self.output / "01_model_static.fbx").is_file())
        self.assertIn("checkpoint ausente", result["items"][0]["rigging_status"])
        self.assertTrue(archive.is_file())


if __name__ == "__main__":
    unittest.main()
