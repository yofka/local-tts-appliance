import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "server-app" / "scripts" / "colab_export_irodori_v5_pdd2.py"
spec = importlib.util.spec_from_file_location("colab_export_irodori_v5_pdd2", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ColabExportIrodoriV5Pdd2Test(unittest.TestCase):
    def test_pdd_time_schedule_two_steps_matches_cosine_grid(self):
        sched = mod.pdd_time_schedule(2)
        self.assertEqual(len(sched), 3)
        self.assertAlmostEqual(sched[0], 1.0, places=6)
        self.assertAlmostEqual(sched[1], math.cos(math.pi / 4.0), places=6)
        self.assertAlmostEqual(sched[2], 0.0, places=6)

    def test_build_v5_pdd_manifest_matches_eight_model_schema(self):
        manifest = mod.build_v5_pdd_manifest(steps=2, quantized_int8=True, include_fast_decoder=True)
        self.assertEqual(manifest["modelVersion"], "v5-pdd-2step")
        self.assertEqual(manifest["samplerType"], "pdd")
        self.assertEqual(manifest["defaultSteps"], 2)
        self.assertEqual(manifest["textEncoderFile"], "text_frontend.int8.onnx")
        self.assertEqual(manifest["styleFrontendFile"], "style_frontend.int8.onnx")
        self.assertEqual(manifest["voiceFrontendFile"], "voice_frontend.int8.onnx")
        self.assertEqual(manifest["prefixEncoderFile"], "prefix_encoder.int8.onnx")
        self.assertEqual(manifest["ditStepFile"], "dit.int8_dyn.onnx")
        self.assertEqual(manifest["decoderFile"], "dacvae_decoder.fp32_dyn.onnx")
        self.assertEqual(manifest["fastDecoderFile"], "fast_decoder_24k.onnx")
        self.assertEqual(manifest["fastDecoderSampleRate"], 24000)

    def test_compute_snr_db(self):
        ref = [1.0, -0.5, 0.25, 0.75]
        self.assertGreater(mod.compute_snr_db(ref, ref), 100.0)
        noisy = [x + 0.01 for x in ref]
        snr = mod.compute_snr_db(ref, noisy)
        self.assertGreater(snr, 30.0)
        self.assertLess(snr, 45.0)

    def test_cli_write_manifest_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pack"
            rc = mod.main(["--output-dir", str(out_dir), "--write-manifest-only"])
            self.assertEqual(rc, 0)
            manifest_file = out_dir / "irodori_manifest.json"
            self.assertTrue(manifest_file.is_file())
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(data["samplerType"], "pdd")
            self.assertEqual(data["defaultSteps"], 2)


if __name__ == "__main__":
    unittest.main()
