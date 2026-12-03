"""Native PowerShell launcher/installer contracts, without network or model weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv

SERVER = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "win32", "Windows PowerShell required")
class WindowsLaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = self.root / "server 中文"
        self.server.mkdir()
        for name in ("start.ps1", "install.ps1", "windows-runtime.ps1"):
            shutil.copy2(SERVER / name, self.server / name)
        venv.EnvBuilder(with_pip=False).create(self.server / ".venv-windows")
        self.model = self.root / "checkpoint ' [中文]"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        (self.model / "model.safetensors").touch()
        (self.server / "sash").mkdir()
        (self.server / "sash/server.py").write_text(
            "import json, os, sys\nfrom pathlib import Path\n"
            "names = ['MODEL_PATH','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','HF_HOME']\n"
            "Path(os.environ['CALL_LOG']).write_text(json.dumps([sys.argv[1:],os.getcwd(),"
            "{k:os.environ[k] for k in names}]))\n")
        (self.server / "sash/check_install.py").write_text(
            "import os, sys\nsys.exit(int(os.getenv('SMOKE_EXIT','0')))\n")
        (self.server / "torch.py").write_text(
            "class cuda:\n is_available=lambda: True\n get_device_capability=lambda: (8,9)\n"
            " get_device_name=lambda: 'fixture'\n")
        (self.root / "uv.cmd").write_text("@exit /b 0\n")
        self.env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                        CALL_LOG=str(self.root / "calls.json"))
        for name in ("MODEL_PATH", "SERVER_HOST", "PORT", "TRITON_CACHE_DIR", "HF_HOME",
                     "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "UV_CACHE_DIR", "SMOKE_EXIT"):
            self.env.pop(name, None)
        self.saved = self.server / ".install-cache/windows/launch.env"

    def invoke(self, name, *args, expected=0, **env):
        result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                 str(self.server / name), *map(str, args)], cwd=self.root,
                                env=dict(self.env, **env), capture_output=True, timeout=30)
        self.assertEqual(result.returncode, expected, (result.stdout, result.stderr))

    def test_saved_paths_host_port_and_cache_overrides(self):
        self.invoke("install.ps1", "-ModelPath", self.model.name)
        self.assertEqual(json.loads(self.saved.read_text(encoding="utf-8"))["modelPath"], str(self.model))
        self.invoke("start.ps1")
        args, cwd, env = json.loads((self.root / "calls.json").read_text())
        self.assertEqual(args, ["--host", "0.0.0.0", "--port", "8000"])
        self.assertEqual(env.pop("MODEL_PATH"), str(self.model))
        for path in env.values():
            self.assertTrue((Path(cwd)/path).resolve().is_relative_to(self.server/".install-cache/windows"))
        override = self.root / "other model"
        shutil.copytree(self.model, override)
        self.invoke("start.ps1", MODEL_PATH=str(override), PORT="8111", SERVER_HOST="127.0.0.1",
                    HF_HOME=str(self.root))
        args, _, env = json.loads((self.root / "calls.json").read_text())
        self.assertEqual(args, ["--host", "127.0.0.1", "--port", "8111"])
        self.assertEqual((env["MODEL_PATH"], env["HF_HOME"]), (str(override), str(self.root)))
        self.invoke("start.ps1", "-ModelPath", self.model, "-ServerHost", "localhost", "-Port", "8222",
                    "-ServerArgs", "--idle-reset-secs=123", MODEL_PATH=str(override), PORT="8111")
        args, _, env = json.loads((self.root / "calls.json").read_text())
        self.assertEqual(args, ["--host", "localhost", "--port", "8222", "--idle-reset-secs=123"])
        self.assertEqual(env["MODEL_PATH"], str(self.model))
        self.invoke("install.ps1", "-ModelPath", override, SMOKE_EXIT="17", expected=17)
        self.assertEqual(json.loads(self.saved.read_text(encoding="utf-8"))["modelPath"], str(self.model))
        self.invoke("install.ps1", "-ModelPath", override)
        self.assertEqual(json.loads(self.saved.read_text(encoding="utf-8"))["modelPath"], str(override))
