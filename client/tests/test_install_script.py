"""Installer tests using native-command shims on macOS/Linux.

Run with PWSH=/path/to/pwsh python -m unittest discover -s client/tests -p test_install_script.py.
The PowerShell tests need pwsh; the install.sh tests need bash on Linux.
These do not substitute for a Windows + GPU or Linux desktop end-to-end test.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PWSH = os.environ.get('PWSH') or shutil.which('pwsh')


@unittest.skipUnless(PWSH and os.name != 'nt', 'Requires pwsh and POSIX command shims')
class PowerShellInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "Lumine space's 中文"
        self.client = self.root / 'client'
        self.client.mkdir(parents=True)
        shutil.copy2(ROOT / 'client/install.ps1', self.client / 'install.ps1')
        self.python = self.client / '.venv/Scripts/python.exe'
        self.python.parent.mkdir(parents=True)
        self.template = f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(),
                        'api': os.getenv('MODEL_API_URL'),
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TEMP', 'TMP')}}) + '\\n')
if os.getenv('FAIL_NATIVE'):
    sys.exit(19)
'''
        self.python.write_text(self.template)
        self.python.chmod(0o755)
        self.log = self.root / 'calls.jsonl'
        self.env = {**os.environ, 'OS': 'Windows_NT', 'CALL_LOG': str(self.log),
                    'TEST_ROOT': str(self.root)}
        self.harness = self.root / 'harness.ps1'
        self.harness.write_text('''$ErrorActionPreference = 'Stop'
$oldApi = 'http://old-endpoint/v1/chat/completions'
$env:MODEL_API_URL = $oldApi
$oldLocation = (Get-Location).Path
$oldStorage = @{}
foreach ($name in @('UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TEMP', 'TMP', 'UV_MANAGED_PYTHON')) {
    $oldStorage[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    & "$env:TEST_ROOT/client/install.ps1"
} finally {
    if ($env:MODEL_API_URL -ne $oldApi) { throw 'API environment was not restored' }
    if ((Get-Location).Path -ne $oldLocation) { throw 'Working directory was not restored' }
    foreach ($name in $oldStorage.Keys) {
        if ([Environment]::GetEnvironmentVariable($name, 'Process') -ne $oldStorage[$name]) {
            throw "Storage environment was not restored: $name"
        }
    }
}
''')

    def run_ps(self, **extra):
        return subprocess.run([PWSH, '-NoProfile', '-File', str(self.harness)],
                              cwd=self.root, env={**self.env, **extra},
                              capture_output=True, text=True, timeout=20)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_installer_runs_dependency_install_and_help(self):
        result = self.run_ps()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(['-m', 'pip', 'install', '-e', str(self.client)], [c['args'] for c in self.calls()])
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])
        for value in self.calls()[-1]['storage'].values():
            self.assertTrue(Path(value).resolve().is_relative_to((self.client / '.install-cache').resolve()))

    def test_installer_stops_on_native_failure(self):
        result = self.run_ps(FAIL_NATIVE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 1)
        self.assertNotIn('Client installation complete', result.stdout)

    def test_first_install_creates_its_own_environment_with_uv(self):
        shutil.rmtree(self.client / '.venv')
        shim_dir = self.root / 'tools'
        shim_dir.mkdir()
        template = self.root / 'python-shim'
        template.write_text(self.template)
        uv = shim_dir / 'uv'
        uv.write_text(f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'Scripts/python.exe'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        uv.chmod(0o755)
        result = self.run_ps(PYTHON_TEMPLATE=str(template),
                             PATH=f'{shim_dir}:{os.environ["PATH"]}')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.python.exists())
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('bash'), 'Requires bash on Linux')
class BashInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "Lumine space's ünïcode"
        self.client = self.root / 'client'
        self.client.mkdir(parents=True)
        shutil.copy2(ROOT / 'client/install.sh', self.client / 'install.sh')
        self.log = self.root / 'calls.jsonl'
        self.template = f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:],
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR')}}) + '\\n')
if os.getenv('DENY_MACOS_PERMISSIONS') and 'Quartz' in ' '.join(sys.argv):
    sys.exit(1)
if os.getenv('FAIL_NATIVE'):
    sys.exit(19)
'''
        self.python = self.client / '.venv/bin/python'
        self.python.parent.mkdir(parents=True)
        self.python.write_text(self.template)
        self.python.chmod(0o755)
        self.tools = self.root / 'tools'
        self.tools.mkdir()
        self.env = {**os.environ, 'CALL_LOG': str(self.log),
                    'PATH': f'{self.tools}:{os.environ["PATH"]}'}

    def tool(self, name, body):
        path = self.tools / name
        path.write_text(f'#!{sys.executable}\n{body}')
        path.chmod(0o755)

    def run_sh(self, *arguments, **extra):
        return subprocess.run(['bash', str(self.client / 'install.sh'), *arguments],
                              cwd=self.root, env={**self.env, **extra},
                              capture_output=True, text=True, timeout=20)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_installer_runs_dependency_install_and_help(self):
        result = self.run_sh()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = [call['args'] for call in self.calls()]
        self.assertIn(['-m', 'pip', 'install', '-e', str(self.client)], arguments)
        self.assertEqual(arguments[-1], ['-m', 'lumine2_client', '--help'])
        for value in self.calls()[-1]['storage'].values():
            self.assertTrue(Path(value).is_relative_to(self.client / '.install-cache'))
        self.assertIn('Client installation complete', result.stdout)

    def test_installer_stops_on_native_failure(self):
        result = self.run_sh(FAIL_NATIVE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 1)
        self.assertNotIn('Client installation complete', result.stdout)
        self.assertIn('Installation failed', result.stderr)

    def test_first_install_creates_its_own_environment_with_uv(self):
        shutil.rmtree(self.client / '.venv')
        template = self.root / 'python-shim'
        template.write_text(self.template)
        self.tool('uv', '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        result = self.run_sh(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.python.exists())
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])

    def test_missing_capture_plugin_is_a_warning_not_a_failure(self):
        self.tool('gst-launch-1.0', '')
        self.tool('gst-inspect-1.0', "import sys\nsys.exit(sys.argv[-1] == 'pipewiresrc')\n")
        result = self.run_sh(WAYLAND_DISPLAY='wayland-0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GStreamer element 'pipewiresrc' is missing", result.stdout)
        self.assertNotIn("'videoconvert' is missing", result.stdout)
        self.assertIn('desktop warning(s)', result.stdout)
        # An X11 session needs ximagesrc instead, which this shim provides.
        result = self.run_sh(WAYLAND_DISPLAY='', XDG_SESSION_TYPE='x11')
        self.assertNotIn('GStreamer element', result.stdout)

    def test_unknown_option_is_rejected_before_any_work(self):
        result = self.run_sh('--bogus')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def macos(self):
        self.tool('uname', "import sys\nprint('arm64' if sys.argv[1:] == ['-m'] else 'Darwin')\n")

    def test_macos_checks_permissions_instead_of_gstreamer_and_uinput(self):
        self.macos()
        result = self.run_sh()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('GStreamer', result.stdout)
        self.assertNotIn('/dev/uinput', result.stdout)
        probes = [' '.join(c['args']) for c in self.calls() if 'Quartz' in ' '.join(c['args'])]
        self.assertEqual(len(probes), 2)
        self.assertTrue(any('CGPreflightScreenCaptureAccess' in probe for probe in probes), probes)
        # Focus tracking uses the Accessibility API, input uses CGEventPost: both need it.
        self.assertTrue(any('CGPreflightPostEventAccess' in probe and 'AXIsProcessTrusted' in probe
                            for probe in probes), probes)
        self.assertIn('Client installation complete. Start Server', result.stdout)

    def test_missing_macos_permissions_are_warnings(self):
        self.macos()
        result = self.run_sh(DENY_MACOS_PERMISSIONS='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Screen Recording', result.stdout)
        self.assertIn('Accessibility', result.stdout)
        self.assertIn('2 desktop warning(s)', result.stdout)


if __name__ == '__main__':
    unittest.main()
