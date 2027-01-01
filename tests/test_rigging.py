"""Pruebas unitarias de wrappers UniRig/Blender sin CUDA ni Blender reales."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import rigging
from rigging import AutoRigError, auto_rig_glb, export_fbx


class RiggingWrapperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.glb"
        self.source.write_bytes(b"textured source glb")
        self.rigged = self.root / "rigged.glb"
        self.fbx = self.root / "rigged.fbx"
        self.unirig_root = self.root / "UniRig"
        self.unirig_root.mkdir()
        (self.unirig_root / "run.py").write_text("# official repo marker\n", encoding="utf-8")
        self.unirig_venv = self.root / "unirig-venv"
        (self.unirig_venv / "bin").mkdir(parents=True)
        self.unirig_python = self.unirig_venv / "bin" / "python"
        self.unirig_python.symlink_to(sys.executable)
        self.env = {
            "UNIRIG_ROOT": str(self.unirig_root),
            "UNIRIG_PYTHON": str(self.unirig_python),
        }

    def test_rejects_missing_or_non_glb_input(self):
        with self.assertRaisesRegex(AutoRigError, "GLB o FBX existente"):
            auto_rig_glb(self.root / "missing.glb", self.rigged)
        obj = self.root / "input.obj"
        obj.write_text("o mesh\n", encoding="utf-8")
        with self.assertRaisesRegex(AutoRigError, "GLB o FBX existente"):
            auto_rig_glb(obj, self.rigged)

    def test_requires_the_isolated_unirig_environment(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(AutoRigError, "requiere UniRig"):
                auto_rig_glb(self.source, self.rigged)

    def test_resolve_unirig_preserves_the_virtualenv_python_symlink(self):
        with mock.patch.dict(os.environ, self.env, clear=True):
            python, root = rigging._resolve_unirig()
        self.assertEqual(python, str(self.unirig_python))
        self.assertTrue(Path(python).is_symlink())
        self.assertEqual(root, self.unirig_root.resolve())

    def test_runs_unirig_orchestrator_and_checks_its_glb(self):
        def fake_run(command, **kwargs):
            self.assertEqual(command[0], str(self.unirig_python))
            self.assertIn(str(rigging.UNIRIG_SCRIPT), command)
            Path(command[command.index("--output") + 1]).write_bytes(b"rigged glb")
            return SimpleNamespace(returncode=0, stdout="GLB riggeado guardado", stderr="")

        with mock.patch.dict(os.environ, self.env, clear=True):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run) as run:
                result = auto_rig_glb(self.source, self.rigged)
        self.assertEqual(result, self.rigged.resolve())
        self.assertEqual(result.read_bytes(), b"rigged glb")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--input") + 1], str(self.source.resolve()))
        self.assertEqual(command[command.index("--unirig-root") + 1], str(self.unirig_root.resolve()))

    def test_auto_rig_accepts_existing_fbx_input_for_independent_rigging(self):
        source_fbx = self.root / "source.fbx"
        source_fbx.write_bytes(b"fbx source")

        def fake_run(command, **kwargs):
            self.assertEqual(command[0], str(self.unirig_python))
            self.assertEqual(command[command.index("--input") + 1], str(source_fbx.resolve()))
            Path(command[command.index("--output") + 1]).write_bytes(b"rigged glb")
            return SimpleNamespace(returncode=0, stdout="done", stderr="")

        with mock.patch.dict(os.environ, self.env, clear=True):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run):
                self.assertEqual(auto_rig_glb(source_fbx, self.rigged), self.rigged.resolve())

    def test_removes_partial_rigged_file_on_subprocess_failure(self):
        def fake_run(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_bytes(b"partial")
            return SimpleNamespace(returncode=1, stdout="", stderr="weight generation failed")

        with mock.patch.dict(os.environ, self.env, clear=True):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(AutoRigError, "weight generation failed"):
                    auto_rig_glb(self.source, self.rigged)
        self.assertFalse(self.rigged.exists())

    def test_timeout_removes_partial_output(self):
        def fake_run(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_bytes(b"partial")
            raise subprocess.TimeoutExpired(command, timeout=3, stderr="still running")

        with mock.patch.dict(os.environ, self.env, clear=True):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(AutoRigError, "límite de 3 segundos"):
                    auto_rig_glb(self.source, self.rigged, timeout=3)
        self.assertFalse(self.rigged.exists())

    def test_auto_rig_rejects_same_or_wrong_output(self):
        with self.assertRaisesRegex(AutoRigError, "salida debe ser un \.glb"):
            auto_rig_glb(self.source, self.root / "bad.fbx")
        with self.assertRaisesRegex(AutoRigError, "distinto"):
            auto_rig_glb(self.source, self.source)

    def test_fbx_export_calls_blender_and_checks_result(self):
        def fake_run(command, **kwargs):
            self.assertEqual(command[0], "/fake/blender")
            self.assertIn(str(rigging.FBX_SCRIPT), command)
            Path(command[command.index("--output") + 1]).write_bytes(b"fbx")
            return SimpleNamespace(returncode=0, stdout="TRELLIS_FBX_OK", stderr="")

        with mock.patch("rigging._resolve_blender", return_value="/fake/blender"):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run) as run:
                result = export_fbx(self.source, self.fbx)
        self.assertEqual(result, self.fbx.resolve())
        self.assertEqual(result.read_bytes(), b"fbx")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--input") + 1], str(self.source.resolve()))

    def test_fbx_export_passes_roblox_profile_and_normal_options(self):
        def fake_run(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_bytes(b"fbx")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch("rigging._resolve_blender", return_value="/fake/blender"):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run) as run:
                export_fbx(
                    self.source,
                    self.fbx,
                    profile="roblox",
                    smooth_normals=True,
                    target_height=5.5,
                    decimate_ratio=0.9,
                )
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--profile") + 1], "roblox")
        self.assertIn("--smooth-normals", command)
        self.assertEqual(command[command.index("--target-height") + 1], "5.5")
        self.assertEqual(command[command.index("--decimate-ratio") + 1], "0.9")

    def test_fbx_export_rejects_invalid_profile_values(self):
        with self.assertRaisesRegex(ValueError, "profile"):
            export_fbx(self.source, self.fbx, profile="r15")
        with self.assertRaisesRegex(ValueError, "decimate_ratio"):
            export_fbx(self.source, self.fbx, decimate_ratio=0.0)

    def test_fbx_export_reports_missing_blender(self):
        with mock.patch("rigging._resolve_blender", side_effect=AutoRigError("No se encontró Blender")):
            with self.assertRaisesRegex(AutoRigError, "Blender"):
                export_fbx(self.source, self.fbx)

    def test_fbx_export_removes_partial_file_on_failure(self):
        def fake_run(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_bytes(b"partial")
            return SimpleNamespace(returncode=2, stdout="", stderr="fbx export failed")

        with mock.patch("rigging._resolve_blender", return_value="/fake/blender"):
            with mock.patch("rigging.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(AutoRigError, "fbx export failed"):
                    export_fbx(self.source, self.fbx)
        self.assertFalse(self.fbx.exists())


if __name__ == "__main__":
    unittest.main()
