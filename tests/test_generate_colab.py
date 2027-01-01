"""Pruebas CPU/simuladas del generador batch de Colab."""

import json
import sys
import struct
import tempfile
import types
import unittest
import zipfile
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from scripts import generate_colab


class CudaOOM(RuntimeError):
    pass


def fake_torch():
    return SimpleNamespace(
        cuda=SimpleNamespace(
            OutOfMemoryError=CudaOOM,
            is_available=lambda: False,
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        )
    )


def write_minimal_glb(path):
    payload = json.dumps({"asset": {"version": "2.0"}}, separators=(",", ":")).encode()
    payload += b" " * ((-len(payload)) % 4)
    total = 12 + 8 + len(payload)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(payload), b"JSON") + payload)


class GenerateColabTests(unittest.TestCase):
    def test_quality_profiles_set_distinct_memory_quality_parameters(self):
        fast = generate_colab.resolve_quality_profile("rapido")
        balanced = generate_colab.resolve_quality_profile("equilibrado")
        high = generate_colab.resolve_quality_profile("alta_calidad")
        self.assertEqual(fast, {"steps": 8, "texture_size": 512, "simplify": 0.75})
        self.assertEqual(balanced, {"steps": 12, "texture_size": 1024, "simplify": 0.35})
        self.assertEqual(high, {"steps": 16, "texture_size": 2048, "simplify": 0.05})
        self.assertGreater(fast["simplify"], balanced["simplify"])
        self.assertGreater(balanced["simplify"], high["simplify"])
        with self.assertRaisesRegex(ValueError, "profile debe ser"):
            generate_colab.resolve_quality_profile("ultra")

    def test_only_official_original_trellis_model_is_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "TRELLIS.2-4B"):
                generate_colab.generate_batch(
                    [Path(temp) / "missing.png"],
                    Path(temp) / "out",
                    model_name="microsoft/TRELLIS.2-4B",
                )

    def test_generation_parameters_are_validated_before_importing_gpu_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            image.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "texture_size"):
                generate_colab.generate_batch([image], Path(temp) / "out", texture_size=300)
            with self.assertRaisesRegex(ValueError, "simplify"):
                generate_colab.generate_batch([image], Path(temp) / "out", simplify=1.0)

    def test_cuda_oom_detection_handles_torch_exception_and_message(self):
        torch = fake_torch()
        self.assertTrue(generate_colab._is_oom(CudaOOM("out of memory"), torch))
        self.assertTrue(generate_colab._is_oom(RuntimeError("CUDA out of memory"), torch))
        self.assertFalse(generate_colab._is_oom(RuntimeError("bad input"), torch))

    def test_pipeline_retries_once_with_fewer_steps_after_oom(self):
        class Pipeline:
            def __init__(self):
                self.steps = []
                self.moves = []

            def preprocess_image(self, image):
                return "prepared"

            def run(self, image, **kwargs):
                self.steps.append(kwargs["sparse_structure_sampler_params"]["steps"])
                if len(self.steps) == 1:
                    raise CudaOOM("CUDA out of memory")
                return {"mesh": ["mesh"], "gaussian": ["gaussian"]}

            def cpu(self):
                self.moves.append("cpu")

            def cuda(self):
                self.moves.append("cuda")

        pipeline = Pipeline()
        result = generate_colab._run_pipeline(
            pipeline,
            object(),
            seed=7,
            torch=fake_torch(),
            name="test",
        )
        self.assertEqual(result["mesh"], ["mesh"])
        self.assertEqual(pipeline.steps, [12, 8])
        self.assertEqual(pipeline.moves, ["cpu", "cuda"])

    def test_high_quality_oom_retry_lowers_steps_without_changing_profile_contract(self):
        class Pipeline:
            def __init__(self):
                self.steps = []

            def preprocess_image(self, image):
                return image

            def run(self, image, **kwargs):
                steps = kwargs["sparse_structure_sampler_params"]["steps"]
                self.steps.append(steps)
                if len(self.steps) == 1:
                    raise CudaOOM("out of memory")
                return {"mesh": ["mesh"], "gaussian": ["gaussian"]}

            def cpu(self):
                pass

            def cuda(self):
                pass

        pipeline = Pipeline()
        generate_colab._run_pipeline(pipeline, object(), seed=1, torch=fake_torch(), name="high", steps=16)
        self.assertEqual(pipeline.steps, [16, 10])

    def test_texture_export_retries_once_at_512_after_oom(self):
        calls = []

        class Exported:
            @staticmethod
            def export(path):
                write_minimal_glb(path)

        class Postprocess:
            @staticmethod
            def to_glb(gaussian, mesh, **kwargs):
                calls.append((kwargs["texture_size"], kwargs["fill_holes"]))
                if len(calls) == 1:
                    raise CudaOOM("out of memory")
                return Exported()

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "model.glb"
            used = generate_colab._export_glb_with_retry(
                Postprocess,
                object(),
                object(),
                output,
                simplify=0.95,
                texture_size=1024,
                fill_holes=True,
                torch=fake_torch(),
            )
            exported_bytes = output.read_bytes()
        self.assertEqual(used, 512)
        self.assertEqual(calls, [(1024, True), (512, False)])
        self.assertEqual(exported_bytes[:4], b"glTF")
        self.assertEqual(struct.unpack_from("<I", exported_bytes, 8)[0], len(exported_bytes))

    def test_generate_only_saves_glb_and_resumes_without_loading_trellis(self):
        class Pipeline:
            def __init__(self):
                self.seeds = []

            def preprocess_image(self, image):
                return image

            def run(self, image, **kwargs):
                self.seeds.append(kwargs["seed"])
                return {"gaussian": [object()], "mesh": [object()]}

            def cpu(self):
                pass

            def cuda(self):
                pass

        class Exported:
            @staticmethod
            def export(path):
                write_minimal_glb(path)

        class Postprocess:
            @staticmethod
            def to_glb(*args, **kwargs):
                return Exported()

        class OpenedImage:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def load(self):
                pass

            def copy(self):
                return object()

        pil = types.ModuleType("PIL")
        pil.Image = SimpleNamespace(open=lambda _path: OpenedImage())
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "input.png"
            image.write_bytes(b"simulated image")
            output = root / "run"
            pipeline = Pipeline()
            runtime = (fake_torch(), pipeline, Postprocess, "Simulated T4", 14 * 1024**3)
            with mock.patch.dict(sys.modules, {"PIL": pil}):
                with mock.patch.object(generate_colab, "_load_runtime", return_value=runtime) as load:
                    archive, manifest = generate_colab.generate_only_batch(
                        [image], output, profile="alta_calidad", resume=False
                    )
                self.assertEqual(load.call_count, 1)
            item = manifest["items"][0]
            self.assertEqual(item["generation_status"], "ok")
            self.assertTrue((output / item["trellis_glb"]).is_file())
            self.assertEqual(manifest["simplify_removal_ratio"], 0.05)
            self.assertEqual(manifest["simplify_retained_ratio"], 0.95)
            self.assertFalse(list(output.glob("*_rigged.glb")))
            self.assertFalse(list(output.glob("*.fbx")))
            self.assertTrue(archive.is_file())
            with mock.patch.dict(sys.modules, {"PIL": pil}):
                with mock.patch.object(generate_colab, "_load_runtime", side_effect=AssertionError("no runtime on resume")):
                    archive_again, resumed = generate_colab.generate_only_batch(
                        [image], output, profile="alta_calidad", resume=True
                    )
            self.assertEqual(archive_again, archive)
            self.assertEqual(resumed["items"][0]["generation_status"], "ok")
            self.assertEqual(pipeline.seeds, [0])

            reseeded_pipeline = Pipeline()
            reseeded_runtime = (fake_torch(), reseeded_pipeline, Postprocess, "Simulated T4", 14 * 1024**3)
            with mock.patch.dict(sys.modules, {"PIL": pil}):
                with mock.patch.object(generate_colab, "_load_runtime", return_value=reseeded_runtime) as load_again:
                    _archive_reseeded, reseeded = generate_colab.generate_only_batch(
                        [image], output, profile="alta_calidad", seed=99, resume=True
                    )
            self.assertEqual(load_again.call_count, 1)
            self.assertEqual(reseeded_pipeline.seeds, [99])
            self.assertEqual(reseeded["items"][0]["seed"], 99)

    def test_pending_generation_is_written_before_runtime_load(self):
        class OpenedImage:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def load(self):
                pass

            def copy(self):
                return object()

        pil = types.ModuleType("PIL")
        pil.Image = SimpleNamespace(open=lambda _path: OpenedImage())
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "input.png"
            image.write_bytes(b"simulated image")
            output = root / "run"
            with mock.patch.dict(sys.modules, {"PIL": pil}):
                with mock.patch.object(generate_colab, "_load_runtime", side_effect=RuntimeError("runtime unavailable")):
                    with self.assertRaisesRegex(RuntimeError, "runtime unavailable"):
                        generate_colab.generate_only_batch([image], output, resume=False)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["items"][0]["generation_status"], "pendiente: TRELLIS todavía no ha producido un GLB completo")
        self.assertEqual(manifest["items"][0]["input_index"], 1)
        self.assertTrue(manifest["items"][0]["input_sha256"])

    def test_custom_step_count_is_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "fake.png"
            image.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "steps debe estar"):
                generate_colab.generate_batch([image], Path(temp) / "out", steps=0)

    def test_archive_contains_manifest_readme_and_valid_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            output.mkdir()
            model = output / "model_trellis.glb"
            model.write_bytes(b"glb bytes")
            archive = Path(temp) / "run.zip"
            manifest = {"model": generate_colab.OFFICIAL_TRELLIS_MODEL, "items": []}
            generate_colab._write_archive(output, archive, manifest)
            self.assertTrue(zipfile.is_zipfile(archive))
            with zipfile.ZipFile(archive) as zipped:
                self.assertIn("manifest.json", zipped.namelist())
                self.assertIn("LEEME_RESULTADOS.txt", zipped.namelist())
                self.assertEqual(zipped.read("model_trellis.glb"), b"glb bytes")
                self.assertEqual(json.loads(zipped.read("manifest.json"))["model"], generate_colab.OFFICIAL_TRELLIS_MODEL)


if __name__ == "__main__":
    unittest.main()
