"""Pruebas simuladas de persistencia y reanudación de fases posteriores a TRELLIS."""

import hashlib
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
            "rigging_signature": {
                "auto_rig": True,
                "seed": 7,
                "input_glb": self.trellis.name,
                "texture": {"mode": "original"},
            },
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
        self.manifest["items"][0]["rigging_signature"] = {
            "auto_rig": True,
            "seed": 7,
            "input_glb": self.trellis.name,
            "texture": {"mode": "original"},
        }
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
        self.assertEqual(item["rigging_signature"], {
            "auto_rig": True,
            "seed": 7,
            "input_glb": self.trellis.name,
            "texture": {"mode": "original"},
        })

    def test_changed_photo_invalidates_cached_hybrid_texture(self):
        input_dir = self.output / "input_images"
        input_dir.mkdir()
        source_image = input_dir / "01_model.png"
        source_image.write_bytes(b"new front photo")
        old_hash = hashlib.sha256(b"old front photo").hexdigest()
        texture_glb = self.output / "01_model_hybrid.glb"
        texture_glb.write_bytes(b"stale hybrid GLB")
        phase_dir = self.output / "texture_runs" / "01_model_sin-hash_hybrid"
        phase_dir.mkdir(parents=True)
        summary = phase_dir / "01_model_summary.json"
        summary.write_text(json.dumps({"status": "ok", "reimported_after": {"uv_layer_count": 1}}), encoding="utf-8")
        self.manifest["items"][0].update({
            "source_image_file": "input_images/01_model.png",
            "texture_status": "ok: previous photo",
            "texture_file": texture_glb.name,
            "texture_summary": summary.relative_to(self.output).as_posix(),
            "texture_signature": {
                "mode": "hybrid",
                "resolution": 2048,
                "front_axis": "auto",
                "up_axis": "auto",
                "source_image_sha256": old_hash,
                "source_views": [],
            },
        })
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

        def fake_texture(_source, target_dir, **_kwargs):
            target_dir = Path(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            generated = target_dir / "01_model_trellis_hybrid.glb"
            generated.write_bytes(b"fresh hybrid GLB")
            report = target_dir / "01_model_summary.json"
            report.write_text(json.dumps({"status": "ok", "reimported_after": {"uv_layer_count": 1}}), encoding="utf-8")
            return target_dir, {"status": "ok", "output_model": generated.name, "summary": report.name, "files": [report.name]}

        def fake_export(_source, destination, **_kwargs):
            Path(destination).write_bytes(b"validated FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "improve_textures", side_effect=fake_texture) as texture:
            with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export):
                _archive, result = finalize_colab.finalize_run(
                    self.output, auto_rig=False, texture_mode="hybrid", texture_resolution=2048
                )
        texture.assert_called_once()
        item = result["items"][0]
        self.assertEqual(item["texture_signature"]["source_image_sha256"], hashlib.sha256(b"new front photo").hexdigest())
        self.assertEqual(item["final_glb"], texture_glb.name)
        self.assertEqual(texture_glb.read_bytes(), b"fresh hybrid GLB")

    def test_hybrid_texture_phase_runs_before_rig_and_rigs_the_textured_glb(self):
        input_dir = self.output / "input_images"
        input_dir.mkdir()
        source_image = input_dir / "01_model.png"
        source_image.write_bytes(b"front photo")
        self.manifest["items"][0]["source_image_file"] = "input_images/01_model.png"
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        rig_inputs = []

        def fake_texture(source, phase_dir, **kwargs):
            phase_dir = Path(phase_dir)
            phase_dir.mkdir(parents=True, exist_ok=True)
            texture_model = phase_dir / "01_model_trellis_hybrid.glb"
            texture_model.write_bytes(b"hybrid GLB")
            summary = phase_dir / "01_model_summary.json"
            summary.write_text(json.dumps({"status": "ok", "reimported_after": {"uv_layer_count": 1}}), encoding="utf-8")
            (phase_dir / "01_model_comparison.png").write_bytes(b"comparison")
            return phase_dir, {
                "status": "ok",
                "output_model": texture_model.name,
                "summary": summary.name,
                "files": [summary.name, "01_model_comparison.png"],
            }

        def fake_rig(source, destination, **kwargs):
            rig_inputs.append(Path(source))
            Path(destination).write_bytes(b"rigged hybrid GLB")
            return Path(destination)

        def fake_export(source, destination, **kwargs):
            Path(destination).write_bytes(b"validated FBX")
            return Path(destination)

        with mock.patch.object(finalize_colab, "improve_textures", side_effect=fake_texture) as texture:
            with mock.patch.object(finalize_colab, "auto_rig_glb", side_effect=fake_rig):
                with mock.patch.object(finalize_colab, "_load_rig_report", return_value=self.metrics()):
                    with mock.patch.object(finalize_colab, "export_fbx", side_effect=fake_export):
                        archive, result = finalize_colab.finalize_run(
                            self.output, auto_rig=True, seed=7, texture_mode="hybrid", texture_resolution=2048
                        )
        texture.assert_called_once()
        self.assertEqual(texture.call_args.kwargs["mode"], "hybrid")
        self.assertEqual(texture.call_args.kwargs["image_path"], source_image)
        self.assertFalse(texture.call_args.kwargs["create_archive"])
        self.assertEqual(rig_inputs, [self.output / "01_model_hybrid.glb"])
        item = result["items"][0]
        self.assertTrue(item["texture_status"].startswith("ok:"))
        self.assertEqual(item["final_glb"], "01_model_rigged.glb")
        self.assertTrue((self.output / "01_model_hybrid.glb").is_file())
        with zipfile.ZipFile(archive) as zipped:
            self.assertIn("01_model_hybrid.glb", zipped.namelist())
            self.assertIn("texture_runs/01_model_sin-hash_hybrid/01_model_comparison.png", zipped.namelist())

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
