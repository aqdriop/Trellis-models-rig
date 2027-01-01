"""Pruebas de orquestación UniRig con comandos simulados (sin checkpoints/GPU)."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import scripts.rig_unirig as runner
from scripts.rig_unirig import UniRigRunError, rig_glb


def write_glb(path: Path, document: dict, binary: bytes = b"") -> None:
    json_bytes = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    binary += b"\x00" * ((-len(binary)) % 4)
    chunks = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    if binary:
        chunks += struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    total = 12 + len(chunks)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + chunks)


RIGGED_BINARY = (
    struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    + struct.pack("<12H", *([0, 0, 0, 0] * 3))
    + struct.pack("<12f", *([1.0, 0.0, 0.0, 0.0] * 3))
    + struct.pack("<6f", 0, 0, 1, 0, 0, 1)
)
RIGGED_DOCUMENT = {
    "asset": {"version": "2.0"},
    "buffers": [{"byteLength": len(RIGGED_BINARY)}],
    "bufferViews": [
        {"buffer": 0, "byteOffset": 0, "byteLength": 36},
        {"buffer": 0, "byteOffset": 36, "byteLength": 24},
        {"buffer": 0, "byteOffset": 60, "byteLength": 48},
        {"buffer": 0, "byteOffset": 108, "byteLength": 24},
    ],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
        {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
        {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"},
    ],
    "skins": [{"joints": [0, 1]}],
    "nodes": [{"name": "root"}, {"name": "hand_index1"}, {"name": "mesh", "mesh": 0, "skin": 0}],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2, "TEXCOORD_0": 3}, "material": 0}]}],
    "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    "images": [{"uri": "data:image/png;base64,aGVsbG8="}],
    "textures": [{"source": 0}],
}


class UniRigRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.glb"
        self.source.write_bytes(b"textured glb")
        self.destination = self.root / "rigged.glb"
        self.unirig_root = self.root / "UniRig"
        self.unirig_root.mkdir()
        (self.unirig_root / "run.py").write_text("# repo marker\n", encoding="utf-8")
        self.venv = self.root / "unirig-venv"
        (self.venv / "bin").mkdir(parents=True)
        self.python = self.venv / "bin" / "python"
        self.python.symlink_to(sys.executable)

    def env(self):
        return {
            "UNIRIG_ROOT": str(self.unirig_root),
            "UNIRIG_PYTHON": str(self.python),
            "TRELLIS_RIG_WORK": str(self.root / "work"),
        }

    @staticmethod
    def make_intermediate(command, content):
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        if content == b"rigged glb":
            write_glb(output, RIGGED_DOCUMENT, RIGGED_BINARY)
        else:
            output.write_bytes(content)

    def test_rigged_glb_validator_checks_skin_and_weight_attributes(self):
        valid = self.root / "valid.glb"
        write_glb(valid, RIGGED_DOCUMENT, RIGGED_BINARY)
        self.assertEqual(runner.validate_rigged_glb(valid, require_texture=True)["asset"]["version"], "2.0")
        summary = runner.summarize_rigged_glb(valid, require_texture=True)
        self.assertEqual(summary["bone_count"], 2)
        self.assertEqual(summary["weighted_bone_count"], 1)
        self.assertEqual(summary["weighted_vertex_count"], 3)
        self.assertEqual(summary["zero_weight_vertex_count"], 0)
        self.assertEqual(summary["uv_primitive_count"], 1)
        self.assertEqual(summary["material_count"], 1)
        self.assertEqual(summary["textured_material_count"], 1)
        self.assertEqual(summary["texture_count"], 1)
        self.assertIn("hand_index1", summary["unweighted_hand_or_digit_bones"])

        normalized = self.root / "normalized-weights.glb"
        normalized_document = json.loads(json.dumps(RIGGED_DOCUMENT))
        normalized_document["buffers"][0]["byteLength"] = 96
        normalized_document["bufferViews"][2] = {"buffer": 0, "byteOffset": 60, "byteLength": 12}
        normalized_document["bufferViews"][3] = {"buffer": 0, "byteOffset": 72, "byteLength": 24}
        normalized_document["accessors"][2]["componentType"] = 5121
        normalized_document["accessors"][2]["normalized"] = True
        normalized_binary = (
            RIGGED_BINARY[:60]
            + bytes([255, 0, 0, 0] * 3)
            + struct.pack("<6f", 0, 0, 1, 0, 0, 1)
        )
        write_glb(normalized, normalized_document, normalized_binary)
        self.assertTrue(runner.summarize_rigged_glb(normalized, require_texture=True)["all_vertices_weighted"])

        no_skin = self.root / "no-skin.glb"
        write_glb(no_skin, {"asset": {"version": "2.0"}, "meshes": [{"primitives": []}]})
        with self.assertRaisesRegex(UniRigRunError, "no declara un skin"):
            runner.validate_rigged_glb(no_skin)

        bad_weight_sums = self.root / "bad-weight-sums.glb"
        malformed_binary = (
            RIGGED_BINARY[:60]
            + struct.pack("<12f", *([0.5, 0.0, 0.0, 0.0] * 3))
            + RIGGED_BINARY[108:]
        )
        write_glb(bad_weight_sums, RIGGED_DOCUMENT, malformed_binary)
        with self.assertRaisesRegex(UniRigRunError, "pesos que suman"):
            runner.validate_rigged_glb(bad_weight_sums)

        no_weights = self.root / "no-weights.glb"
        write_glb(no_weights, {
            "asset": {"version": "2.0"},
            "skins": [{"joints": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        })
        with self.assertRaisesRegex(UniRigRunError, "JOINTS_0/WEIGHTS_0"):
            runner.validate_rigged_glb(no_weights)

    def test_tail_is_defined_and_safely_reads_or_ignores_missing_logs(self):
        log = self.root / "unirig.log"
        log.write_text("uno\ndos\ntres\n", encoding="utf-8")
        self.assertEqual(runner._tail(log, 2), "dos\ntres")
        self.assertEqual(runner._tail(self.root / "missing.log"), "")

    def test_texture_validation_fails_if_merge_drops_source_images(self):
        no_material = self.root / "no-material.glb"
        no_material_document = json.loads(json.dumps(RIGGED_DOCUMENT))
        no_material_document.pop("materials")
        no_material_document["meshes"][0]["primitives"][0].pop("material")
        write_glb(no_material, no_material_document, RIGGED_BINARY)
        with self.assertRaisesRegex(UniRigRunError, "material que use"):
            runner.validate_rigged_glb(no_material, require_texture=True)

        untextured = self.root / "untextured.glb"
        document = dict(RIGGED_DOCUMENT)
        document.pop("images")
        document.pop("textures")
        write_glb(untextured, document, RIGGED_BINARY)
        with self.assertRaisesRegex(UniRigRunError, "no conserva.*textura"):
            runner.validate_rigged_glb(untextured, require_texture=True)

    def test_accepts_fbx_and_stages_neighbor_texture_files(self):
        source = self.root / "existing model.fbx"
        source.write_bytes(b"fbx bytes")
        texture_dir = self.root / "textures"
        texture_dir.mkdir()
        texture = texture_dir / "body.png"
        texture.write_bytes(b"png bytes")
        calls = []

        def fake_stream(command, *, cwd, env, log_path):
            calls.append([str(part) for part in command])
            joined = " ".join(str(part) for part in command)
            if "generate_skeleton.sh" in joined:
                self.make_intermediate(command, b"skeleton fbx")
            elif "generate_skin.sh" in joined:
                self.make_intermediate(command, b"skinned fbx")
            elif "src.inference.merge" in joined:
                self.make_intermediate(command, b"rigged glb")

        with mock.patch.dict(os.environ, self.env(), clear=True):
            with mock.patch.object(runner, "_stream_command", side_effect=fake_stream):
                result = rig_glb(source, self.destination, keep_work=True)
        self.assertEqual(runner.validate_rigged_glb(result)["textures"], [{"source": 0}])
        jobs = list((self.root / "work").glob("unirig-*"))
        self.assertEqual(len(jobs), 1)
        self.assertTrue((jobs[0] / "input" / "model.fbx").is_symlink())
        self.assertEqual((jobs[0] / "input" / "textures").resolve(), texture_dir.resolve())
        skeleton_call = next(call for call in calls if "generate_skeleton.sh" in " ".join(call))
        self.assertEqual(Path(skeleton_call[skeleton_call.index("--input") + 1]).suffix, ".fbx")
        self.assertEqual(Path(skeleton_call[skeleton_call.index("--input") + 1]).stem, "model")

    def test_runs_official_skeleton_skin_and_merge_commands_in_venv_python(self):
        calls = []
        environments = []

        def fake_stream(command, *, cwd, env, log_path):
            calls.append([str(part) for part in command])
            environments.append(dict(env))
            joined = " ".join(str(part) for part in command)
            if "generate_skeleton.sh" in joined:
                self.make_intermediate(command, b"skeleton fbx")
            elif "generate_skin.sh" in joined:
                self.make_intermediate(command, b"skinned fbx")
            elif "src.inference.merge" in joined:
                self.make_intermediate(command, b"rigged glb")

        stdout = io.StringIO()
        with mock.patch.dict(os.environ, self.env(), clear=True):
            with mock.patch.object(runner, "_stream_command", side_effect=fake_stream):
                with contextlib.redirect_stdout(stdout):
                    result = rig_glb(self.source, self.destination)
        self.assertEqual(result, self.destination.resolve())
        self.assertEqual(runner.validate_rigged_glb(result)["skins"][0]["joints"], [0, 1])
        self.assertEqual(len(calls), 5)  # entorno, checkpoints, skeleton, skinning, merge
        for index in (0, 1, 4):
            self.assertEqual(calls[index][0], str(self.python))
        for environment in environments:
            self.assertEqual(environment["UNIRIG_PYTHON"], str(self.python))
            self.assertEqual(environment["VIRTUAL_ENV"], str(self.venv))
            self.assertEqual(environment["PATH"].split(os.pathsep)[0], str(self.python.parent))
        self.assertIn("experiments/skeleton/articulation-xl_quantization_256/model.ckpt", calls[1][-1])
        self.assertIn("experiments/skin/articulation-xl/model.ckpt", calls[1][-1])
        skeleton_call = next(call for call in calls if "generate_skeleton.sh" in " ".join(call))
        skin_call = next(call for call in calls if "generate_skin.sh" in " ".join(call))
        self.assertEqual(Path(skeleton_call[skeleton_call.index("--input") + 1]).stem,
                         Path(skeleton_call[skeleton_call.index("--output") + 1]).stem)
        self.assertEqual(Path(skeleton_call[skeleton_call.index("--input") + 1]).stem,
                         Path(skin_call[skin_call.index("--input") + 1]).stem)
        self.assertEqual(skin_call[skin_call.index("--data_name") + 1], "raw_data.npz")
        self.assertTrue(any("src.inference.merge" in " ".join(call) for call in calls))
        self.assertTrue((self.unirig_root / "configs" / "model" / "trellis_colab_t4_skin.yaml").is_file())
        self.assertNotIn("Intermedios y registros conservados", stdout.getvalue())

    def test_official_merge_segfault_falls_back_to_blender_with_correspondence_report(self):
        blender = self.root / "blender"
        blender.write_text("fake blender executable", encoding="utf-8")
        blender.chmod(0o755)
        env = {**self.env(), "BLENDER_BIN": str(blender)}
        calls = []

        def fake_stream(command, *, cwd, env, log_path):
            calls.append([str(part) for part in command])
            joined = " ".join(str(part) for part in command)
            if "generate_skeleton.sh" in joined:
                self.make_intermediate(command, b"skeleton fbx")
            elif "generate_skin.sh" in joined:
                self.make_intermediate(command, b"skinned fbx")
            elif "src.inference.merge" in joined:
                raise UniRigRunError("merge oficial código 139 (segmentation fault)")
            elif "merge_unirig_blender.py" in joined:
                output = Path(command[command.index("--output") + 1])
                write_glb(output, RIGGED_DOCUMENT, RIGGED_BINARY)
                summary = Path(command[command.index("--summary") + 1])
                summary.write_text(json.dumps({
                    "correspondence": {"passed": True, "p95_distance": 0.001},
                    "deformation_checks": {"wrists": {"status": "movimiento_detectado"}},
                }), encoding="utf-8")

        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(runner, "_stream_command", side_effect=fake_stream):
                result = rig_glb(self.source, self.destination)
        self.assertEqual(result, self.destination.resolve())
        self.assertTrue(any("merge_unirig_blender.py" in " ".join(call) for call in calls))
        blender_call = next(call for call in calls if "merge_unirig_blender.py" in " ".join(call))
        self.assertIn("--smooth-normals", blender_call)
        skin_call = next(call for call in calls if "generate_skin.sh" in " ".join(call))
        self.assertEqual(skin_call[skin_call.index("--data_name") + 1], "raw_data.npz")
        report = json.loads(self.destination.with_name("rigged.rig_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["merge_method"], "blender_spatial_fallback")
        self.assertIn("139", report["official_merge_fallback_reason"])
        self.assertTrue(report["spatial_correspondence"]["passed"])
        self.assertEqual(report["deformation_checks"]["wrists"]["status"], "movimiento_detectado")

    def test_failure_keeps_intermediates_for_diagnosis_and_removes_bad_output(self):
        calls = []

        def fail_skin(command, *, cwd, env, log_path):
            calls.append([str(part) for part in command])
            joined = " ".join(str(part) for part in command)
            if "generate_skeleton.sh" in joined:
                self.make_intermediate(command, b"skeleton")
            elif "generate_skin.sh" in joined:
                raise UniRigRunError("checkpoint de skinning ausente")

        stdout = io.StringIO()
        with mock.patch.dict(os.environ, self.env(), clear=True):
            with mock.patch.object(runner, "_stream_command", side_effect=fail_skin):
                with contextlib.redirect_stdout(stdout):
                    with self.assertRaisesRegex(UniRigRunError, "checkpoint de skinning"):
                        rig_glb(self.source, self.destination)
        self.assertFalse(self.destination.exists())
        jobs = list((self.root / "work").glob("unirig-*"))
        self.assertEqual(len(jobs), 1)
        self.assertTrue((jobs[0] / "input" / "model.glb").is_file())
        self.assertIn(str(jobs[0]), stdout.getvalue())

    def test_rejects_missing_setup_and_non_glb_input(self):
        with mock.patch.dict(os.environ, self.env(), clear=True):
            with self.assertRaisesRegex(UniRigRunError, "debe ser un GLB o FBX existente"):
                rig_glb(self.root / "missing.obj", self.destination)
            with self.assertRaisesRegex(UniRigRunError, "No se encontró el Python"):
                rig_glb(self.source, self.destination, unirig_python=self.root / "missing-python")


if __name__ == "__main__":
    unittest.main()
