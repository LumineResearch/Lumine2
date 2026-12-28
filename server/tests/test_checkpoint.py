"""Checkpoint shard reading on CPU: backend per platform, identical tensors, errors."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from sash import checkpoint

TENSORS = {
    "model.a.bf16": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
    "model.a.f32": torch.linspace(-1.0, 1.0, 5, dtype=torch.float32),
    "model.b.i64": torch.tensor([1, -2, 3], dtype=torch.int64),
    "model.b.empty": torch.empty(0, 7, dtype=torch.bfloat16),
}


class SafetensorsBackendTests(unittest.TestCase):
    def test_windows_reads_shards_with_pread(self):
        self.assertEqual(checkpoint.safetensors_backend("win32"), "pread")

    def test_other_platforms_keep_mmap(self):
        for platform in ("linux", "darwin"):
            with self.subTest(platform=platform):
                self.assertEqual(checkpoint.safetensors_backend(platform), "mmap")

    def test_default_follows_the_running_platform(self):
        for platform, backend in (("win32", "pread"), ("linux", "mmap")):
            with self.subTest(platform=platform), \
                    mock.patch.object(checkpoint.sys, "platform", platform):
                self.assertEqual(checkpoint.safetensors_backend(), backend)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        save_file({k: v for k, v in TENSORS.items() if ".a." in k},
                  str(self.path / "model-00001-of-00002.safetensors"))
        save_file({k: v for k, v in TENSORS.items() if ".b." in k},
                  str(self.path / "model-00002-of-00002.safetensors"))

    def test_shards_open_with_the_platform_backend(self):
        # ``mmap`` is the safetensors default and is not passed, see the next test.
        real = checkpoint.safe_open
        for platform, backend in (("win32", "pread"), ("linux", None)):
            opened = []

            def spy(*args, **kwargs):
                opened.append(kwargs.get("backend"))
                return real(*args, **kwargs)

            with self.subTest(platform=platform), \
                    mock.patch.object(checkpoint.sys, "platform", platform), \
                    mock.patch.object(checkpoint, "safe_open", side_effect=spy):
                checkpoint.Checkpoint(self.path).close()
                self.assertEqual(opened, [backend, backend])

    def test_mmap_opens_with_safetensors_older_than_the_backend_argument(self):
        # safe_open() takes ``backend`` since safetensors 0.8.0. An environment that was
        # not created by install.sh (ROCm) can hold an older release.
        real = checkpoint.safe_open

        def safe_open_before_0_8(filename, framework, device="cpu"):
            return real(filename, framework=framework, device=device)

        with mock.patch.object(checkpoint, "safe_open", safe_open_before_0_8):
            for backend in (None, "mmap"):
                with self.subTest(backend=backend), \
                        mock.patch.object(checkpoint.sys, "platform", "linux"):
                    sd = checkpoint.Checkpoint(self.path, backend=backend)
                    try:
                        self.assertTrue(torch.equal(sd["model.b.i64"], TENSORS["model.b.i64"]))
                    finally:
                        sd.close()

    def test_both_backends_return_identical_tensors_across_shards(self):
        for backend in ("mmap", "pread"):
            with self.subTest(backend=backend):
                sd = checkpoint.Checkpoint(self.path, backend=backend)
                try:
                    self.assertEqual(sorted(sd), sorted(TENSORS))
                    for key, expected in TENSORS.items():
                        self.assertIn(key, sd)
                        loaded = sd[key]
                        self.assertEqual(loaded.dtype, expected.dtype, key)
                        self.assertEqual(loaded.shape, expected.shape, key)
                        self.assertTrue(torch.equal(loaded, expected), key)
                finally:
                    sd.close()

    def test_tensors_stay_valid_after_close(self):
        for backend in ("mmap", "pread"):
            with self.subTest(backend=backend):
                sd = checkpoint.Checkpoint(self.path, backend=backend)
                kept = sd["model.a.bf16"]
                sd.close()
                self.assertTrue(torch.equal(kept, TENSORS["model.a.bf16"]))

    def test_missing_key_raises_key_error(self):
        sd = checkpoint.Checkpoint(self.path)
        self.addCleanup(sd.close)
        self.assertNotIn("model.missing", sd)
        with self.assertRaises(KeyError):
            sd["model.missing"]

    def test_directory_without_shards_is_refused(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                checkpoint.Checkpoint(empty)


if __name__ == "__main__":
    unittest.main()
