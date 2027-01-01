"""Pruebas estructurales y de ejecución simulada del cuaderno Colab (sin red/GPU/Gradio)."""

import ast
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from support import NOTEBOOK, SETUP_SCRIPT, load_build_module

build = load_build_module()


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def source_of(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def cell_by_id(cell_id):
    for cell in load_notebook()["cells"]:
        if cell["id"] == cell_id:
            return cell
    raise KeyError(cell_id)


class NotebookStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = load_notebook()
        cls.cells = cls.notebook["cells"]

    def test_is_nbformat_4_with_unique_valid_cell_ids(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        ids = [cell["id"] for cell in self.cells]
        self.assertEqual(len(ids), len(set(ids)))
        for cell_id in ids:
            self.assertRegex(cell_id, r"^[A-Za-z0-9_-]{1,64}$")

    def test_code_cells_are_valid_python_and_have_no_stored_outputs(self):
        for cell in self.cells:
            if cell["cell_type"] != "code":
                continue
            ast.parse(source_of(cell), filename=cell["id"])
            self.assertEqual(cell["outputs"], [], cell["id"])
            self.assertIsNone(cell["execution_count"], cell["id"])

    def test_gpu_is_optional_and_colab_t4_limit_is_described(self):
        self.assertNotIn("accelerator", self.notebook["metadata"])
        self.assertNotIn("gpuType", self.notebook["metadata"].get("colab", {}))
        text = "\n".join(source_of(cell) for cell in self.cells if cell["cell_type"] == "markdown")
        self.assertIn("24 GB", text)
        self.assertIn("16 GB", text)
        self.assertIn("14,56 GiB", text)
        self.assertIn("runtime CPU", text)
        self.assertIn("no se ejecutaron en blender real", text.lower())

    def test_pinned_version_matches_the_bundle_version(self):
        build.validate_notebook(NOTEBOOK.read_bytes())

    def test_open_in_colab_badge_points_to_the_tagged_notebook(self):
        self.assertIn(build.colab_url(), source_of(cell_by_id("intro")))

    def test_referenced_repo_files_exist(self):
        text = "\n".join(source_of(cell) for cell in self.cells if cell["cell_type"] == "markdown")
        paths = set(re.findall(r"`(colab/[\w./-]+)`", text))
        self.assertIn("colab/setup_colab.sh", paths)
        self.assertIn("colab/requirements-colab.lock", paths)
        self.assertIn("colab/requirements-unirig.txt", paths)
        for rel in paths:
            self.assertTrue((SETUP_SCRIPT.parents[1] / rel).is_file(), rel)

    def test_has_exact_checkbox_text_and_no_public_gradio_flow(self):
        code = "\n".join(source_of(cell) for cell in self.cells if cell["cell_type"] == "code")
        self.assertIn('description="Enable Auto-Rigging"', code)
        self.assertIn("PERSIST_TO_DRIVE = False", code)
        self.assertIn("QUALITY_PROFILE", code)
        self.assertIn("RIG_EXPORT_PROFILE", code)
        self.assertIn("multiview", code)
        self.assertIn("improve_textures.py", code)
        self.assertIn('"--mode", "texture"', code)
        self.assertIn('"--mode", "unirig"', code)
        self.assertNotIn("gradio.live", code.lower())
        self.assertNotIn("share=true", code.lower())
        self.assertIn("google.colab", code)

    def test_numbered_titles_match_setup_instructions(self):
        titles = [
            line
            for cell in self.cells
            if cell["cell_type"] == "code"
            for line in source_of(cell).splitlines()
            if line.startswith("#@title")
        ]
        self.assertEqual(len(titles), 5)
        self.assertTrue(titles[0].startswith("#@title 1 ·"))
        self.assertTrue(titles[1].startswith("#@title 2 ·"))
        self.assertTrue(titles[2].startswith("#@title 3 ·"))
        self.assertTrue(titles[3].startswith("#@title 4 ·"))
        self.assertTrue(titles[4].startswith("#@title 5 ·"))
        self.assertIn("Generar modelos", SETUP_SCRIPT.read_text(encoding="utf-8"))


FAKE_SETUP = """#!/usr/bin/env bash
set -euo pipefail
echo "instalacion falsa; work=${TRELLIS_COLAB_WORK}"
cat > "${TRELLIS_COLAB_WORK}/trellis_colab_env.sh" <<EOF
export FAKE_ENV_LOADED=yes
EOF
"""


@unittest.skipUnless(
    os.name == "posix" and shutil.which("git") and shutil.which("bash"),
    "requiere Linux/macOS con git y bash",
)
class NotebookExecutionTests(unittest.TestCase):
    """Ejecuta las celdas reales contra Git, GPU y utilidades Colab simulados."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.work = root / "work"
        self.work.mkdir()
        self.stubs = root / "stubs"
        self.stubs.mkdir()
        self.origin = root / "origin"
        self.make_stubs()
        self.make_origin()
        path = str(self.stubs) + os.pathsep + os.environ.get("PATH", "")
        patcher = mock.patch.dict(os.environ, {"PATH": path})
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_stubs(self):
        smi = self.stubs / "nvidia-smi"
        smi.write_text('#!/bin/sh\necho "Tesla T4, 15360, 7.5"\n', encoding="utf-8")
        smi.chmod(0o755)
        (self.stubs / "python").symlink_to(sys.executable)

    def make_origin(self):
        (self.origin / "colab").mkdir(parents=True)
        (self.origin / "colab" / "setup_colab.sh").write_text(FAKE_SETUP, encoding="utf-8")
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@example.com",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@example.com",
        )
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "inicial"], ["tag", "v9.9.9"]):
            subprocess.run(["git", *args], cwd=self.origin, check=True, capture_output=True, env=env)

    def cell_code(self, cell_id):
        code = source_of(cell_by_id(cell_id))
        if cell_id == "descargar-codigo":
            code = code.replace('WORK = Path("/content") if Path("/content").is_dir() else Path.cwd()', "WORK = Path(%r)" % str(self.work))
            code, n_url = re.subn(r'^REPO_URL = ".*?"', "REPO_URL = %r" % str(self.origin), code, flags=re.M)
            code, n_ref = re.subn(r'^REPO_REF = ".*?"', 'REPO_REF = "v9.9.9"', code, flags=re.M)
            self.assertEqual((n_url, n_ref), (1, 1))
        return code

    def run_cell(self, cell_id, namespace, stdout=None):
        compiled = compile(self.cell_code(cell_id), "<celda %s>" % cell_id, "exec")
        with contextlib.redirect_stdout(stdout or io.StringIO()):
            exec(compiled, namespace)

    def prepared_namespace(self):
        namespace = {"__name__": "__main__"}
        self.run_cell("descargar-codigo", namespace)
        return namespace

    def test_download_cell_checks_gpu_and_clones_project(self):
        namespace = {"__name__": "__main__"}
        out = io.StringIO()
        self.run_cell("descargar-codigo", namespace, out)
        self.assertTrue((namespace["REPO_DIR"] / "colab" / "setup_colab.sh").is_file())
        self.assertIn("Tesla T4", out.getvalue())
        self.assertIn("Código listo:", out.getvalue())

    def test_drive_toggle_points_model_cache_and_results_to_drive(self):
        namespace = {"__name__": "__main__"}
        code = self.cell_code("descargar-codigo")
        code = code.replace("PERSIST_TO_DRIVE = False", "PERSIST_TO_DRIVE = True")
        drive_root = self.work / "mounted-drive" / "MyDrive"
        code = code.replace('Path("/content/drive/MyDrive")', "Path(%r)" % str(drive_root))
        modules, _downloaded = self.fake_colab_modules()
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(os.environ, {}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(code, "<drive cell>", "exec"), namespace)
                cache_env = os.environ["TRELLIS_CACHE_ROOT"]
                results_env = os.environ["TRELLIS_RESULTS_DIR"]
        self.assertEqual(namespace["DRIVE_ROOT"], drive_root / "Trellis-models-rig")
        self.assertTrue(namespace["CACHE_ROOT"].is_dir())
        self.assertTrue(namespace["RESULTS_DIR"].is_dir())
        self.assertEqual(cache_env, str(namespace["CACHE_ROOT"]))
        self.assertEqual(results_env, str(namespace["RESULTS_DIR"]))
        self.assertEqual(namespace["UV_CACHE_DIR"], self.work / "uv-cache")
        self.assertTrue(namespace["UV_CACHE_DIR"].is_dir())

    def test_download_cell_allows_texture_only_on_cpu(self):
        namespace = {"__name__": "__main__"}
        out = io.StringIO()
        with mock.patch("shutil.which", return_value=None):
            self.run_cell("descargar-codigo", namespace, out)
        self.assertTrue((namespace["REPO_DIR"] / "colab" / "setup_colab.sh").is_file())
        self.assertIn("no se detectó gpu", out.getvalue().lower())
        self.assertIn("celda 5", out.getvalue().lower())

    def test_rerunning_download_resets_only_checkout(self):
        namespace = self.prepared_namespace()
        edited = namespace["REPO_DIR"] / "app.py"
        edited.write_text("# editado por el usuario\n", encoding="utf-8")
        self.run_cell("descargar-codigo", namespace)
        self.assertFalse(edited.exists())
        self.assertTrue(namespace["REPO_DIR"].is_dir())

    def test_install_cell_runs_in_order_and_checks_env_marker(self):
        namespace = self.prepared_namespace()
        out = io.StringIO()
        self.run_cell("instalar", namespace, out)
        self.assertTrue(namespace["ENV_FILE"].is_file())
        self.assertIn("instalacion falsa", out.getvalue())
        self.assertIn("modo instalado: all", out.getvalue().lower())

    def test_generate_cell_uploads_many_images_and_downloads_zip_without_gradio(self):
        namespace = self.prepared_namespace()
        self.run_cell("instalar", namespace)
        modules, downloaded = self.fake_colab_modules()
        run_calls = []

        def fake_run(command, cwd=None, env=None, on_output=None):
            run_calls.append((command, cwd, env))
            shell_parts = __import__("shlex").split(command[2])
            output_dir = Path(shell_parts[shell_parts.index("--output-dir") + 1])
            archive = output_dir.parent / (output_dir.name + ".zip")
            archive.write_bytes(b"simulated result zip")
            print("generación simulada")

        namespace["run"] = fake_run
        with mock.patch.dict(sys.modules, modules):
            self.run_cell("generar", namespace)
        self.assertEqual(namespace["auto_rig_checkbox"].description, "Enable Auto-Rigging")
        self.assertEqual(len(namespace["input_paths"]), 2)
        self.assertTrue(namespace["zip_path"].is_file())
        self.assertEqual(downloaded, [namespace["zip_path"]])
        self.assertEqual(len(run_calls), 2)  # TRELLIS genera primero; finalizer corre UniRig/Blender después.
        generation_command = run_calls[0][0][2]
        finalization_command = run_calls[1][0][2]
        self.assertIn("--generate-only", generation_command)
        self.assertIn("generate_colab.py", generation_command)
        self.assertIn("finalize_colab.py", finalization_command)
        self.assertIn("--auto-rig", finalization_command)
        self.assertNotIn("app.py", generation_command + finalization_command)

    def test_generate_cell_requires_installation(self):
        namespace = self.prepared_namespace()
        modules, _downloaded = self.fake_colab_modules()
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "Falta el entorno instalado"):
                self.run_cell("generar", namespace)

    def test_independent_rig_cell_installs_only_unirig_when_needed(self):
        namespace = self.prepared_namespace()
        modules, downloaded = self.fake_colab_modules({"existing.glb": b"glb bytes"})
        calls = []

        def fake_run(command, cwd=None, env=None, on_output=None):
            calls.append((command, cwd, env))
            if command[:2] == ["bash", str(namespace["REPO_DIR"] / "colab" / "setup_colab.sh")]:
                venv = self.work / "unirig-venv"
                (venv / "bin").mkdir(parents=True, exist_ok=True)
                (venv / "bin" / "python").symlink_to(sys.executable)
                unirig_root = self.work / "UniRig"
                unirig_root.mkdir(parents=True, exist_ok=True)
                (unirig_root / "run.py").write_text("# repo\n", encoding="utf-8")
                blender = self.work / "blender" / "blender"
                blender.parent.mkdir(parents=True, exist_ok=True)
                blender.write_text("fake blender\n", encoding="utf-8")
                return
            output_dir = Path(command[command.index("--output-dir") + 1])
            archive = output_dir.parent / (output_dir.name + ".zip")
            archive.write_bytes(b"simulated rig zip")

        namespace["run"] = fake_run
        with mock.patch.dict(sys.modules, modules):
            with mock.patch("subprocess.run", return_value=types.SimpleNamespace(returncode=0, stdout="", stderr="")):
                self.run_cell("riggear-modelos", namespace)
        self.assertEqual(len(calls), 2)
        setup_command = calls[0][0]
        self.assertEqual(setup_command[-2:], ["--mode", "unirig"])
        rig_command = calls[1][0]
        self.assertEqual(rig_command[0], str(self.work / "unirig-venv" / "bin" / "python"))
        self.assertIn("rig_model_colab.py", rig_command[1])
        self.assertIn(str(namespace["input_dir"] / "existing.glb"), rig_command)
        self.assertEqual(rig_command[rig_command.index("--profile") + 1], "standard")
        self.assertTrue(namespace["archive"].is_file())
        self.assertEqual(downloaded, [namespace["archive"]])

    @staticmethod
    def fake_colab_modules(uploaded=None):
        class Checkbox:
            def __init__(self, value, description, indent=False):
                self.value = value
                self.description = description

        widget_module = types.ModuleType("ipywidgets")
        widget_module.Checkbox = Checkbox
        ipy_display = types.ModuleType("IPython.display")
        ipy_display.display = lambda widget: None
        ipython = types.ModuleType("IPython")
        ipython.display = ipy_display

        google = types.ModuleType("google")
        colab = types.ModuleType("google.colab")
        if uploaded is None:
            uploaded = {"personaje.png": b"png bytes", "objeto.jpg": b"jpg bytes"}
        files_module = types.SimpleNamespace(upload=lambda: uploaded, download=lambda path: downloads.append(Path(path)))
        downloads = []
        colab.files = files_module
        colab.drive = types.SimpleNamespace(mount=lambda mountpoint: None)
        google.colab = colab
        return (
            {
                "IPython": ipython,
                "IPython.display": ipy_display,
                "ipywidgets": widget_module,
                "google": google,
                "google.colab": colab,
                "google.colab.drive": colab.drive,
            },
            downloads,
        )

    def test_run_streams_output_and_reports_exit_code(self):
        namespace = self.prepared_namespace()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaisesRegex(RuntimeError, "código 3"):
                namespace["run"](["bash", "-c", "echo salida; echo error >&2; exit 3"])
        self.assertIn("salida", out.getvalue())
        self.assertIn("error", out.getvalue())

    def test_run_keeps_carriage_returns_for_progress_bars(self):
        namespace = self.prepared_namespace()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            namespace["run"](["bash", "-c", "printf '10%%\\r50%%\\r100%%\\n'"])
        self.assertEqual(out.getvalue(), "10%\r50%\r100%\n")

    def test_interrupt_stops_the_whole_process_group(self):
        namespace = self.prepared_namespace()
        pids = []

        def interrupt_after_first_output(text):
            pids.extend(int(number) for number in re.findall(r"^(\d+)$", text, re.M))
            raise KeyboardInterrupt

        started = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                namespace["run"](["bash", "-c", "echo $$; sleep 60 & wait"], on_output=interrupt_after_first_output)
        self.assertLess(time.time() - started, 15)
        self.assertEqual(len(pids), 1)
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(pids[0], 0)


if __name__ == "__main__":
    unittest.main()
