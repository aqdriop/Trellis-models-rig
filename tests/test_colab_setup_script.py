"""Pruebas de la instalación Colab y sus requisitos, sin GPU/red/compilaciones."""

import ast
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from support import LOCK_INPUT, LOCKFILE, ROOT, SETUP_SCRIPT

BASH = shutil.which("bash")
PHASES = (
    "phase_apt phase_cuda phase_python phase_trellis_torch phase_trellis_deps phase_kaolin "
    "phase_rasterizer phase_nvdiffrast phase_trellis phase_unirig phase_blender phase_verify"
).split()
EXPECTED_STEP_ORDER = [
    "Paquetes del sistema y compilador GCC 12",
    "Toolkit CUDA 12.1 para extensiones nativas",
    "Entornos Python aislados",
    "PyTorch 2.4.0 + CUDA 12.1 (TRELLIS)",
    "Dependencias base TRELLIS y xformers",
    "Kaolin 0.17.0 en el entorno TRELLIS",
    "Compilar diff-gaussian-rasterization sin build isolation",
    "Compilar nvdiffrast sin build isolation",
    "Descargar código oficial TRELLIS",
    "Dependencias UniRig + ruedas PyG + checkpoint remoto bajo demanda",
    "Descargar Blender 4.5.14 para FBX",
    "Verificar CUDA, entornos Python, Kaolin, Hugging Face y Blender",
]


@unittest.skipUnless(BASH, "requiere bash")
class SetupScriptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.stubs = self.root / "stubs"
        self.stubs.mkdir()

    def bash(self, body, path=None, **extra_env):
        env = dict(os.environ, TRELLIS_COLAB_WORK=str(self.work))
        env["PATH"] = path if path is not None else str(self.stubs) + os.pathsep + env.get("PATH", "")
        env.update(extra_env)
        script = 'source "%s"\n%s' % (SETUP_SCRIPT, body)
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True, env=env, timeout=60)

    def fake_nvidia_smi(self, line):
        stub = self.stubs / "nvidia-smi"
        stub.write_text('#!/bin/sh\necho "%s"\n' % line, encoding="utf-8")
        stub.chmod(0o755)

    def test_has_valid_bash_syntax(self):
        result = subprocess.run([BASH, "-n", str(SETUP_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("shellcheck"), "shellcheck no está instalado")
    def test_passes_shellcheck(self):
        result = subprocess.run(["shellcheck", "-x", str(SETUP_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_embedded_verification_programs_are_valid_python(self):
        text = SETUP_SCRIPT.read_text(encoding="utf-8")
        programs = re.findall(r"<<'PY'\n(.*?)\nPY\n", text, re.S)
        self.assertEqual(len(programs), 3)
        kaolin, trellis, unirig = [ast.parse(program) for program in programs]

        def imported_modules(tree):
            modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
            modules |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
            return modules

        kaolin_imports = imported_modules(kaolin)
        self.assertIn("kaolin", kaolin_imports)
        self.assertIn("sys", kaolin_imports)
        trellis_imports = imported_modules(trellis)
        self.assertIn("trellis.pipelines", trellis_imports)
        self.assertIn("trellis.utils", trellis_imports)
        self.assertIn("torch", trellis_imports)
        self.assertIn("kaolin", trellis_imports)
        unirig_imports = imported_modules(unirig)
        self.assertIn("flash_attn.modules.mha", unirig_imports)
        self.assertIn("torch", unirig_imports)
        self.assertIn("huggingface_hub", unirig_imports)
        self.assertIn("sys", unirig_imports)

    def test_is_executable(self):
        self.assertTrue(os.access(SETUP_SCRIPT, os.X_OK))

    def test_pinned_versions_are_well_formed(self):
        names = "TRELLIS_COMMIT UNIRIG_COMMIT MIPSPLAT_COMMIT BLENDER_SHA256 BLENDER_VERSION BLENDER_URL CUDA_RUNFILE_URL TORCH_SPEC TORCHVISION_SPEC TORCH_INDEX XFORMERS_SPEC NVDIFFRAST_REF KAOLIN_VERSION KAOLIN_WHEEL_URL"
        result = self.bash("for v in %s; do printf '%%s=%%s\\n' \"$v\" \"${!v}\"; done" % names)
        self.assertEqual(result.returncode, 0, result.stderr)
        values = dict(line.split("=", 1) for line in result.stdout.splitlines())
        for key in ("TRELLIS_COMMIT", "UNIRIG_COMMIT", "MIPSPLAT_COMMIT"):
            self.assertRegex(values[key], r"^[0-9a-f]{40}$")
        self.assertRegex(values["BLENDER_SHA256"], r"^[0-9a-f]{64}$")
        self.assertIn(values["BLENDER_VERSION"], values["BLENDER_URL"])
        self.assertTrue(values["BLENDER_URL"].startswith("https://download.blender.org/"))
        self.assertIn("12.1.1", values["CUDA_RUNFILE_URL"])
        self.assertEqual(values["TORCH_SPEC"], "torch==2.4.0")
        self.assertEqual(values["TORCHVISION_SPEC"], "torchvision==0.19.0")
        self.assertTrue(values["TORCH_INDEX"].endswith("/cu121"))
        self.assertEqual(values["XFORMERS_SPEC"], "xformers==0.0.27.post2")
        self.assertRegex(values["NVDIFFRAST_REF"], r"^v\d+\.\d+\.\d+$")
        self.assertEqual(values["KAOLIN_VERSION"], "0.17.0")
        self.assertEqual(
            values["KAOLIN_WHEEL_URL"],
            "https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html",
        )

    def test_kaolin_installs_into_trellis_venv_and_is_verified_there(self):
        python = self.root / "trellis-python"
        python.write_text(
            '#!/bin/sh\nif [ "$1" = "-c" ]; then exit 1; fi\ncat > "$KAOLIN_VERIFY_LOG"\n',
            encoding="utf-8",
        )
        python.chmod(0o755)
        body = (
            'TRELLIS_PYTHON=%r; '
            'uv_trellis() { printf "%%s\\n" "$@" >"$KAOLIN_INSTALL_LOG"; }; '
            'phase_kaolin'
        ) % str(python)
        result = self.bash(
            body,
            KAOLIN_INSTALL_LOG=str(self.root / "install.log"),
            KAOLIN_VERIFY_LOG=str(self.root / "verify.py"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        install = (self.root / "install.log").read_text(encoding="utf-8")
        self.assertIn("--find-links", install)
        self.assertIn("https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html", install)
        self.assertIn("kaolin==0.17.0", install)
        verify = (self.root / "verify.py").read_text(encoding="utf-8")
        self.assertIn("import kaolin", verify)
        self.assertIn("sys.executable", verify)

    def test_gpu_detection_selects_architecture_and_warns_about_t4(self):
        cases = {
            "Tesla T4, 15360, 7.5": ("7.5", "16 GB"),
            "NVIDIA L4, 23034, 8.9": ("8.9", ""),
            "NVIDIA A100-SXM4-40GB, 40960, 8.0": ("8.0", ""),
            "NVIDIA H100 80GB HBM3, 81559, 9.0": ("9.0", ""),
            "Tesla T4, 15360, [N/A]": ("7.5;8.0;8.6;8.9;9.0", ""),
        }
        for line, (arch, warning) in cases.items():
            with self.subTest(gpu=line):
                result = self.bash('parse_gpu "%s"; check_gpu; echo "ARCH=$ARCH"' % line)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("ARCH=%s" % arch, result.stdout)
                if warning:
                    self.assertIn(warning, result.stderr)

    def test_parses_gpu_fields(self):
        result = self.bash('parse_gpu "NVIDIA RTX A6000 , 49140 , 8.6"; echo "[$GPU_NAME][$GPU_MEM_MIB][$GPU_CC]"')
        self.assertEqual(result.stdout.strip(), "[NVIDIA RTX A6000][49140][8.6]")

    def test_rejects_blackwell_and_too_small_gpu(self):
        blackwell = self.bash('parse_gpu "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0"; check_gpu')
        self.assertEqual(blackwell.returncode, 1)
        self.assertIn("Blackwell", blackwell.stderr)
        small = self.bash('parse_gpu "Small GPU, 7168, 7.5"; check_gpu')
        self.assertEqual(small.returncode, 1)
        self.assertIn("menos de 8 GiB", small.stderr)

    def test_preflight_fails_without_a_gpu(self):
        bin_dir = self.root / "minimal-bin"
        bin_dir.mkdir()
        for tool in ("uname", "id", "python3", "df", "awk", "head", "mkdir", "dirname", "tr", "sed", "cat"):
            found = shutil.which(tool)
            if not found:
                self.skipTest("falta la herramienta %s" % tool)
            (bin_dir / tool).symlink_to(found)
        result = self.bash("preflight", path=str(bin_dir))
        self.assertEqual(result.returncode, 1)
        self.assertIn("No hay GPU", result.stderr)

    def test_env_file_exports_colab_paths_and_disables_gradio_sharing(self):
        self.bash('ARCH="7.5"; write_env_file')
        env_file = self.work / "trellis_colab_env.sh"
        self.assertTrue(env_file.is_file())
        names = "CUDA_HOME TORCH_CUDA_ARCH_LIST CC CXX ATTN_BACKEND SPCONV_ALGO TRELLIS_ROOT UNIRIG_ROOT TRELLIS_PYTHON UNIRIG_PYTHON BLENDER_BIN VIRTUAL_ENV PYTHONPATH HF_HOME TORCH_HOME UV_CACHE_DIR TRELLIS_CACHE_ROOT TRELLIS_RESULTS_DIR"
        result = subprocess.run(
            [BASH, "-c", 'source "%s"; for v in %s; do printf "%%s=%%s\\n" "$v" "${!v}"; done; echo "PATH=$PATH"' % (env_file, names)],
            capture_output=True,
            text=True,
            env=dict(os.environ, PATH="/usr/bin:/bin"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        values = dict(line.split("=", 1) for line in result.stdout.splitlines())
        self.assertEqual(values["TORCH_CUDA_ARCH_LIST"], "7.5")
        self.assertEqual(values["CUDA_HOME"], "/opt/cuda-12.1")
        self.assertEqual((values["CC"], values["CXX"]), ("gcc-12", "g++-12"))
        self.assertEqual(values["ATTN_BACKEND"], "xformers")
        self.assertEqual(values["SPCONV_ALGO"], "native")
        self.assertEqual(values["TRELLIS_ROOT"], str(self.work / "TRELLIS"))
        self.assertEqual(values["UNIRIG_ROOT"], str(self.work / "UniRig"))
        self.assertEqual(values["TRELLIS_PYTHON"], str(self.work / "trellis-venv" / "bin" / "python"))
        self.assertEqual(values["UNIRIG_PYTHON"], str(self.work / "unirig-venv" / "bin" / "python"))
        self.assertEqual(values["BLENDER_BIN"], str(self.work / "blender" / "blender"))
        self.assertEqual(values["VIRTUAL_ENV"], str(self.work / "trellis-venv"))
        self.assertIn(str(ROOT), values["PYTHONPATH"])
        self.assertTrue(
            values["PATH"].startswith(
                str(self.work / "trellis-venv" / "bin")
                + ":"
                + str(self.work / "unirig-venv" / "bin")
                + ":/opt/cuda-12.1/bin:"
            )
        )
        self.assertEqual(values["TRELLIS_CACHE_ROOT"], str(self.work / "trellis-cache"))
        self.assertEqual(values["TRELLIS_RESULTS_DIR"], str(self.work / "trellis-results"))
        self.assertEqual(values["HF_HOME"], str(self.work / "trellis-cache" / "huggingface"))
        self.assertEqual(values["TORCH_HOME"], str(self.work / "trellis-cache" / "torch"))
        self.assertEqual(values["UV_CACHE_DIR"], str(self.work / "uv-cache"))
        self.assertNotIn("GRADIO_SHARE", env_file.read_text(encoding="utf-8"))

    def test_step_reports_success_and_shows_log_on_request(self):
        result = self.bash('ok() { echo "hola desde la fase"; }; step "Fase OK" ok; step --show "Fase con salida" ok')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Fase OK", result.stdout)
        self.assertEqual(result.stdout.count("hola desde la fase"), 1)

    def test_step_emits_heartbeat_and_log_tail_on_failure(self):
        slow = self.bash('slow() { sleep 3.2; }; step "Fase lenta" slow', TRELLIS_COLAB_HEARTBEAT="1")
        self.assertEqual(slow.returncode, 0, slow.stderr)
        self.assertGreaterEqual(len([line for line in slow.stdout.splitlines() if line.strip().startswith("…")]), 2)
        bad = self.bash('bad() { echo "linea1"; echo "boom" >&2; return 3; }; step "Fase mala" bad; echo "NO LLEGA"')
        self.assertEqual(bad.returncode, 1)
        self.assertNotIn("NO LLEGA", bad.stdout)
        self.assertIn("Falló: Fase mala", bad.stderr)
        self.assertIn("boom", bad.stderr)

    def stub_every_phase(self):
        phases = PHASES + ["phase_apt_texture", "phase_verify_texture"]
        return "\n".join("%s() { touch \"%s/ran_%s\"; }" % (phase, self.work, phase) for phase in phases)

    def test_main_runs_every_phase_in_order(self):
        self.fake_nvidia_smi("Tesla T4, 15360, 7.5")
        result = self.bash(self.stub_every_phase() + "\nmain")
        self.assertEqual(result.returncode, 0, result.stderr)
        titles = [line[2:] for line in result.stdout.splitlines() if line.startswith("▶ ")]
        self.assertEqual(len(titles), len(EXPECTED_STEP_ORDER), titles)
        for title, expected in zip(titles, EXPECTED_STEP_ORDER):
            self.assertTrue(title.startswith(expected), "%r no empieza por %r" % (title, expected))
        for phase in PHASES:
            self.assertTrue((self.work / ("ran_" + phase)).exists(), phase)
        self.assertIn("Instalación y comprobaciones de dependencias completadas", result.stdout)
        self.assertTrue((self.work / "trellis_colab_env.sh").is_file())

    def test_unirig_skin_stage_uses_raw_data_name_and_blender_fallback_script(self):
        source = (ROOT / "scripts" / "rig_unirig.py").read_text(encoding="utf-8")
        self.assertIn('"--data_name",\n                "raw_data.npz"', source)
        self.assertIn("merge_unirig_blender.py", source)
        self.assertIn("--max-distance-ratio", source)
        self.assertTrue((ROOT / "scripts" / "merge_unirig_blender.py").is_file())

    def test_unirig_mode_skips_trellis_and_does_not_create_its_venv(self):
        self.fake_nvidia_smi("Tesla T4, 15360, 7.5")
        result = self.bash(self.stub_every_phase() + "\nmain --mode unirig")
        self.assertEqual(result.returncode, 0, result.stderr)
        for phase in ("phase_trellis_torch", "phase_trellis_deps", "phase_kaolin", "phase_rasterizer", "phase_nvdiffrast", "phase_trellis"):
            self.assertFalse((self.work / ("ran_" + phase)).exists(), phase)
        self.assertTrue((self.work / "ran_phase_unirig").exists())
        self.assertIn("Entornos Python aislados (modo unirig)", result.stdout)

    def test_texture_mode_needs_no_gpu_cuda_trellis_or_unirig(self):
        result = self.bash(self.stub_every_phase() + "\nmain --mode texture")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no requiere GPU, CUDA, TRELLIS ni UniRig", result.stdout)
        self.assertTrue((self.work / "ran_phase_apt_texture").exists())
        self.assertTrue((self.work / "ran_phase_blender").exists())
        self.assertTrue((self.work / "ran_phase_verify_texture").exists())
        for phase in ("phase_cuda", "phase_python", "phase_trellis", "phase_unirig", "phase_trellis_torch"):
            self.assertFalse((self.work / ("ran_" + phase)).exists(), phase)

    def test_rejects_unknown_install_mode(self):
        result = self.bash("main --mode unknown")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Modo no válido", result.stderr)

    def test_main_installs_nothing_on_unsupported_gpu(self):
        self.fake_nvidia_smi("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0")
        result = self.bash(self.stub_every_phase() + "\nmain")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Blackwell", result.stderr)
        self.assertEqual(list(self.work.glob("ran_*")), [])

    def test_help_prints_usage_and_mentions_colab_path(self):
        result = subprocess.run([BASH, str(SETUP_SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("Instalador idempotente", result.stdout)
        self.assertIn("TRELLIS_COLAB_WORK", result.stdout)


NAME_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.!+\-]+)$")
UTILS3D_COMMIT = "9a4eb15e4021b67b12c460c7057d642626897ec8"


def lock_entries():
    entries = {}
    for line in LOCKFILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = NAME_PIN.match(line)
        if match:
            entries[match.group(1).lower().replace("_", "-")] = match.group(2)
        else:
            entries[line.split(" @ ")[0].strip().lower()] = line
    return entries


class LockfileTests(unittest.TestCase):
    def test_every_line_is_pinned_or_the_pinned_utils3d_commit(self):
        for line in LOCKFILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("utils3d @ "):
                self.assertTrue(line.endswith("@" + UTILS3D_COMMIT), line)
            else:
                self.assertRegex(line, NAME_PIN, line)

    def test_excludes_torch_and_cuda_extensions_installed_separately(self):
        entries = lock_entries()
        for name in ("torch", "torchvision", "xformers", "nvdiffrast", "diff-gaussian-rasterization", "triton", "gradio"):
            self.assertNotIn(name, entries)
        self.assertFalse([name for name in entries if name.startswith("nvidia-")])

    def test_matches_trellis_constraints(self):
        entries = lock_entries()
        self.assertTrue(entries["numpy"].startswith("1."))
        self.assertLess(int(entries["setuptools"].split(".")[0]), 76)
        self.assertIn("spconv-cu120", entries)
        self.assertIn("utils3d", entries)

    def test_every_direct_colab_requirement_is_locked(self):
        names = set()
        for line in LOCK_INPUT.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.add(re.split(r"[ <>=!~@\[]", line, maxsplit=1)[0].lower().replace("_", "-"))
        self.assertTrue(names)
        self.assertEqual(sorted(name for name in names if name not in lock_entries()), [])

    def test_colab_uses_shared_app_dependencies_but_excludes_gradio(self):
        colab_lines = [line.strip() for line in LOCK_INPUT.read_text(encoding="utf-8").splitlines()]
        root_lines = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#") and not line.lower().startswith("gradio")
        ]
        colab_names = {
            re.split(r"[ <>=!~@\[]", line, maxsplit=1)[0].lower().replace("_", "-")
            for line in colab_lines
            if line and not line.startswith("#")
        }
        for line in root_lines:
            name = re.split(r"[ <>=!~@\[]", line, maxsplit=1)[0].lower().replace("_", "-")
            self.assertIn(name, colab_names, "requirements-colab.in debe incluir %r" % line)
        self.assertNotIn("gradio", lock_entries())

    def test_unirig_requirements_skip_flash_attention_and_pin_t4_packages(self):
        req = (ROOT / "colab" / "requirements-unirig.txt").read_text(encoding="utf-8")
        installed_names = [
            line.strip().split("==", 1)[0]
            for line in req.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertNotIn("flash_attn", installed_names)
        self.assertIn("python-box==7.3.2", req)
        self.assertIn("transformers==4.51.3", req)
        self.assertIn("bpy==4.2.0", req)


if __name__ == "__main__":
    unittest.main()
