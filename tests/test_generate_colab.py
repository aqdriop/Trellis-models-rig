"""Pruebas CPU/simuladas del generador batch de Colab."""

import json
import tempfile
import unittest
import zipfile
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


class GenerateColabTests(unittest.TestCase):
    def test_quality_profiles_set_distinct_memory_quality_parameters(self):
        fast = generate_colab.resolve_quality_profile("rapido")
        balanced = generate_colab.resolve_quality_profile("equilibrado")
        high = generate_colab.resolve_quality_profile("alta_calidad")
        self.assertEqual(fast, {"steps": 8, "texture_size": 512, "simplify": 0.75})
        self.assertEqual(balanced, {"steps": 12, "texture_size": 1024, "simplify": 0.95})
        self.assertEqual(high, {"steps": 16, "texture_size": 2048, "simplify": 0.99})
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
                Path(path).write_bytes(b"glb")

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
        self.assertEqual(exported_bytes, b"glb")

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
