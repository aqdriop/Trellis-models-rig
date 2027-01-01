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


def write_glb(path: Path, document: dict) -> None:
    json_bytes = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    total = 12 + 8 + len(json_bytes)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes)


RIGGED_DOCUMENT = {
    "asset": {"version": "2.0"},
    "skins": [{"joints": [0]}],
    "nodes": [{"mesh": 0, "skin": 0}],
    "meshes": [{"primitives": [{"attributes": {"JOINTS_0": 0, "WEIGHTS_0": 1}}]}],
    "images": [{"uri": "texture.png"}],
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
            write_glb(output, RIGGED_DOCUMENT)
        else:
            output.write_bytes(content)

    def test_rigged_glb_validator_checks_skin_and_weight_attributes(self):
        valid = self.root / "valid.glb"
        write_glb(valid, RIGGED_DOCUMENT)
        self.assertEqual(runner.validate_rigged_glb(valid)["asset"]["version"], "2.0")

        no_skin = self.root / "no-skin.glb"
        write_glb(no_skin, {"asset": {"version": "2.0"}, "meshes": [{"primitives": []}]})
        with self.assertRaisesRegex(UniRigRunError, "no declara un skin"):
            runner.validate_rigged_glb(no_skin)

        no_weights = self.root / "no-weights.glb"
        write_glb(no_weights, {
            "asset": {"version": "2.0"},
            "skins": [{"joints": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        })
        with self.assertRaisesRegex(UniRigRunError, "JOINTS_0/WEIGHTS_0"):
            runner.validate_rigged_glb(no_weights)

    def test_texture_validation_fails_if_merge_drops_source_images(self):
        untextured = self.root / "untextured.glb"
        document = dict(RIGGED_DOCUMENT)
        document.pop("images")
        document.pop("textures")
        write_glb(untextured, document)
        with self.assertRaisesRegex(UniRigRunError, "no conserva imágenes/texturas"):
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
        self.assertEqual(runner.validate_rigged_glb(result)["skins"][0]["joints"], [0])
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
        self.assertIn("predict_skeleton.npz", skin_call)
        self.assertTrue(any("src.inference.merge" in " ".join(call) for call in calls))
        self.assertTrue((self.unirig_root / "configs" / "model" / "trellis_colab_t4_skin.yaml").is_file())
        self.assertNotIn("Intermedios y registros conservados", stdout.getvalue())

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
