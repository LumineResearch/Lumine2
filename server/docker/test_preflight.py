"""Host-only preflight checks without a running Docker daemon."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import preflight


class DockerChecks(unittest.TestCase):
    def test_docker_engine_and_compose(self) -> None:
        with patch.object(
            preflight,
            "_run",
            side_effect=["linux|x86_64|/var/lib/docker", "29.10.1", "5.8.1"],
        ):
            info = preflight.check_docker()
        self.assertEqual(info["platform"], "linux/amd64")
        self.assertEqual(info["compose_version"], "5.8.1")

    def test_inspect_and_select_one_gpu(self) -> None:
        row = "GPU-123, NVIDIA GeForce RTX 5090, 12.0, 621.47, 20480"
        with patch.object(preflight, "_run", return_value=row):
            gpus = preflight.inspect_gpus("lumine2:test")
        self.assertEqual(preflight.select_gpus(gpus, [])[0]["uuid"], "GPU-123")
        self.assertEqual(gpus[0]["free_mib"], 20480)

    def test_multiple_gpus_require_uuid_and_preserve_order(self) -> None:
        gpus = [
            {"uuid": "GPU-1", "name": "one", "compute_capability": "12.0"},
            {"uuid": "GPU-2", "name": "two", "compute_capability": "12.0"},
        ]
        with self.assertRaisesRegex(preflight.DeployError, "Multiple GPUs"):
            preflight.select_gpus(gpus, [])
        self.assertEqual(preflight.select_gpus(gpus, ["gpu-2"])[0]["uuid"], "GPU-2")
        self.assertEqual(
            [gpu["uuid"] for gpu in preflight.select_gpus(gpus, ["gpu-2", "GPU-1"])],
            ["GPU-2", "GPU-1"],
        )

    def test_invalid_gpu_selections(self) -> None:
        gpus = [
            {"uuid": "GPU-1", "name": "one", "compute_capability": "12.0"},
            {"uuid": "GPU-2", "name": "two", "compute_capability": "12.0"},
        ]
        with self.assertRaisesRegex(preflight.DeployError, "more than once"):
            preflight.select_gpus(gpus, ["GPU-1", "gpu-1"])
        with self.assertRaisesRegex(preflight.DeployError, "was not found"):
            preflight.select_gpus(gpus, ["GPU-3"])
        with self.assertRaisesRegex(preflight.DeployError, "one or two GPUs"):
            preflight.select_gpus(gpus, ["GPU-1", "GPU-2", "GPU-3"])

    def test_tp2_requires_matching_compute_capability(self) -> None:
        gpus = [
            {"uuid": "GPU-1", "name": "one", "compute_capability": "12.0"},
            {"uuid": "GPU-2", "name": "two", "compute_capability": "9.0"},
        ]
        with self.assertRaisesRegex(preflight.DeployError, "matching compute capability"):
            preflight.select_gpus(gpus, ["GPU-1", "GPU-2"])


class ModelChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        (self.path / "config.json").write_text("{}", encoding="utf-8")
        (self.path / "tokenizer.json").write_text("{}", encoding="utf-8")
        (self.path / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_sharded_checkpoint(self) -> None:
        (self.path / "model-00001.safetensors").write_bytes(b"model")
        index = {"weight_map": {"layer": "model-00001.safetensors"}}
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )
        preflight.check_model_dir(self.path)

    def test_unsharded_checkpoint(self) -> None:
        (self.path / "model.safetensors").write_bytes(b"model")
        preflight.check_model_dir(self.path)

    def test_index_cannot_escape_model_dir(self) -> None:
        index = {"weight_map": {"layer": "../elsewhere.safetensors"}}
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )
        with self.assertRaisesRegex(preflight.DeployError, "Unsafe shard path"):
            preflight.check_model_dir(self.path)

    def test_index_requires_all_shards(self) -> None:
        index = {"weight_map": {"layer": "missing.safetensors"}}
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )
        with self.assertRaisesRegex(preflight.DeployError, "missing or empty"):
            preflight.check_model_dir(self.path)


if __name__ == "__main__":
    unittest.main()
