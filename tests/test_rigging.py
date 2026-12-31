"""Pruebas unitarias de wrappers UniRig/Blender sin CUDA ni Blender reales."""

import os
import subprocess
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
        self.unirig_python = self.root / "python"
        self.unirig_python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.unirig_python.chmod(0o755)
        self.env = {
            "UNIRIG_ROOT": str(self.unirig_root),
            "UNIRIG_PYTHON": str(self.unirig_python),
        }

    def test_rejects_missing_or_non_glb_input(self):
        with self.assertRaisesRegex(AutoRigError, "GLB existente"):
            auto_rig_glb(self.root / "missing.glb", self.rigged)
        obj = self.root / "input.obj"
        obj.write_text("o mesh\n", encoding="utf-8")
        with self.assertRaisesRegex(AutoRigError, "GLB existente"):
            auto_rig_glb(obj, self.rigged)

    def test_requires_the_isolated_unirig_environment(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(AutoRigError, "requiere UniRig"):
                auto_rig_glb(self.source, self.rigged)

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
