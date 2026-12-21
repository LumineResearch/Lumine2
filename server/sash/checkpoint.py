"""Lazy, read-only view of a sharded safetensors checkpoint."""
import sys
from pathlib import Path

from safetensors import safe_open


def safetensors_backend(platform=None):
    """Return the safetensors backend for reading checkpoint shards on this platform.

    On Windows every shard opened through the default ``mmap`` backend adds its full
    size to the system commit charge for as long as it stays open, even before any
    tensor is read (issue #49: +4.59 GiB for one 4.57 GiB shard). Holding all BF16
    shards open while loading can exhaust the commit limit and end in a CUDA OOM
    although VRAM is free. ``pread`` reads each tensor on demand without mapping the
    file. Other platforms keep ``mmap``.
    """
    platform = sys.platform if platform is None else platform
    return "pread" if platform == "win32" else "mmap"


class Checkpoint:
    """Lazy view of a safetensors checkpoint.

    Reads tensors on demand instead of loading all BF16 weights into host RAM
    simultaneously.
    """

    def __init__(self, path, *, backend=None):
        backend = safetensors_backend() if backend is None else backend
        # safe_open() takes ``backend`` since safetensors 0.8.0 and maps the file by
        # default. Leaving the default out keeps older releases working, which an
        # environment that install.sh did not create (ROCm) may still hold.
        options = {} if backend == "mmap" else {"backend": backend}
        self.shards, self.owner = {}, {}
        for shard in sorted(Path(path).glob("*.safetensors")):
            handle = safe_open(shard, framework="pt", device="cpu", **options)
            self.shards[shard.name] = handle
            for key in handle.keys():
                self.owner[key] = shard.name
        if not self.shards:
            raise FileNotFoundError(f"No .safetensors shards in {path}")

    def __iter__(self):
        return iter(self.owner)

    def __contains__(self, key):
        return key in self.owner

    def __getitem__(self, key):
        return self.shards[self.owner[key]].get_tensor(key)

    def close(self):
        self.shards.clear()
