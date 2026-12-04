"""Tests for the NVIDIA GPU detection helper."""

import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client import gpu  # noqa: E402


def completed(stdout, returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


TWO_GPUS = """0, GPU-3080-aaaa, NVIDIA GeForce RTX 3080, 10240, Disabled
1, GPU-5090-bbbb, NVIDIA GeForce RTX 5090, 32607, Enabled
"""

TWO_SUPPORTED = """0, GPU-h100-aaaa, NVIDIA H100 80GB HBM3, 81559, Disabled
1, GPU-5090-bbbb, NVIDIA GeForce RTX 5090, 32607, Enabled
"""


class DetectTests(unittest.TestCase):
    def detect(self, stdout, returncode=0):
        with patch.object(gpu.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(gpu.subprocess, "run", return_value=completed(stdout, returncode)):
            return gpu.detect_gpus()

    def test_supported_and_unsupported_gpus_are_marked(self):
        gpus = self.detect(TWO_GPUS)
        self.assertEqual([item.name for item in gpus], [
            "NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 5090"])
        self.assertFalse(gpus[0].supported)
        self.assertTrue(gpus[1].supported)
        self.assertTrue(gpus[1].display_active)
        self.assertEqual(gpu.recommend(gpus).uuid, "GPU-5090-bbbb")

    def test_a_non_display_card_is_preferred(self):
        gpus = self.detect(TWO_SUPPORTED)
        self.assertEqual(gpu.recommend(gpus).name, "NVIDIA H100 80GB HBM3")

    def test_missing_nvidia_smi_is_an_error(self):
        with patch.object(gpu.shutil, "which", return_value=None):
            with self.assertRaisesRegex(gpu.GpuError, "nvidia-smi was not found"):
                gpu.detect_gpus()

    def test_old_driver_falls_back_without_display_active(self):
        outputs = [
            completed("", 1, "unknown field"),
            completed("0, GPU-5090-bbbb, NVIDIA GeForce RTX 5090, 32607\n", 0),
        ]
        with patch.object(gpu.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(gpu.subprocess, "run", side_effect=outputs):
            gpus = gpu.detect_gpus()
        self.assertEqual(len(gpus), 1)
        self.assertFalse(gpus[0].display_active)
        self.assertTrue(gpus[0].supported)


class CliTests(unittest.TestCase):
    def run_cli(self, argv, stdout):
        with patch.object(gpu, "detect_gpus", return_value=stdout), \
                patch("sys.stdout", new=io.StringIO()) as output:
            status = gpu.main(argv)
        return status, output.getvalue()

    def test_shell_prints_the_export(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        status, output = self.run_cli(["--shell"], gpus)
        self.assertEqual(status, 0)
        self.assertIn("export CUDA_VISIBLE_DEVICES='GPU-5090-bbbb'", output)

    def test_json_contains_the_recommendation(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        status, output = self.run_cli(["--json"], gpus)
        self.assertEqual(status, 0)
        data = json.loads(output)
        self.assertEqual(data["recommended"]["uuid"], "GPU-5090-bbbb")
        self.assertEqual(len(data["gpus"]), 2)

    def test_require_supported_fails_without_a_supported_gpu(self):
        gpus = gpu._parse_lines(
            "0, GPU-3080-aaaa, NVIDIA GeForce RTX 3080, 10240, Disabled\n",
            has_display=True)
        status, _ = self.run_cli(["--require-supported"], gpus)
        self.assertEqual(status, 1)

class CheckServerTests(unittest.TestCase):
    def test_check_server_accepts_the_recommended_gpu(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        response = io.BytesIO(json.dumps({"gpu": "NVIDIA GeForce RTX 5090"}).encode())
        with patch.object(gpu.request, "urlopen", return_value=response), \
                patch("sys.stdout", new=io.StringIO()) as output:
            status = gpu.check_server("http://127.0.0.1:8000", gpus, gpu.recommend(gpus))
        self.assertEqual(status, 0)
        self.assertIn("Server GPU", output.getvalue())

    def test_check_server_rejects_an_unsupported_gpu(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        response = io.BytesIO(json.dumps({"gpu": "NVIDIA GeForce RTX 3080"}).encode())
        with patch.object(gpu.request, "urlopen", return_value=response), \
                patch("sys.stdout", new=io.StringIO()) as output:
            status = gpu.check_server("http://127.0.0.1:8000", gpus, gpu.recommend(gpus))
        self.assertEqual(status, 1)
        self.assertIn("NOT supported", output.getvalue())

    def test_check_server_uses_arch_when_health_has_no_gpu_name(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        response = io.BytesIO(json.dumps({"arch_name": "sm120"}).encode())
        with patch.object(gpu.request, "urlopen", return_value=response), \
                patch("sys.stdout", new=io.StringIO()) as output:
            status = gpu.check_server("http://127.0.0.1:8000", gpus, gpu.recommend(gpus))
        self.assertEqual(status, 0)
        self.assertIn("sm120", output.getvalue())
        self.assertIn("Local recommended GPU", output.getvalue())

    def test_check_server_rejects_an_unsupported_arch(self):
        gpus = gpu._parse_lines(TWO_GPUS, has_display=True)
        response = io.BytesIO(json.dumps({"arch_name": "sm86"}).encode())
        with patch.object(gpu.request, "urlopen", return_value=response), \
                patch("sys.stdout", new=io.StringIO()) as output:
            status = gpu.check_server("http://127.0.0.1:8000", gpus, gpu.recommend(gpus))
        self.assertEqual(status, 1)
        self.assertIn("NOT supported", output.getvalue())


if __name__ == "__main__":
    unittest.main()
