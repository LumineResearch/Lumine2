"""CPU tests for sash.autotune: reading bench reports, choosing a setting, applying a saved one."""
import http.server
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from sash import autotune
from sash.autotune import Candidate, Result

BF16 = Candidate("bf16", 131072)
FP8 = Candidate("fp8", 131072)
FP8_64K = Candidate("fp8", 65536)
FP8_32K_PINNED = Candidate("fp8", 32768, pinned_embed=True)


def bench_report(free_gib=12.7, rows=((1024, 96.0, 112.0), (122880, 133.0, 146.0)),
                 status="WARN", vram="PASS", zero_jit="PASS", golden="SKIP"):
    """The parts of a `python -m sash.bench --json-out` report that autotune reads."""
    return {
        "schema": "sash_bench_v1",
        "overall_status": status,
        "environment": {"gpu_name": "NVIDIA GeForce RTX 5090"},
        "checks": {
            "vram_audit": {"status": vram, "free_phys_after_warmup_gib": free_gib, "warnings": []},
            "zero_jit": {"status": zero_jit},
            "golden_fidelity": {"status": golden, "reason": "fingerprint mismatch"},
            "latency_profile": [
                {"context_tokens": ctx, "action": {"engine_e2e_ms": {"p50": p50, "p95": p95}}}
                for ctx, p50, p95 in rows
            ],
        },
    }


def measured(candidate, free_gib=12.0, p95=150.0):
    return Result(candidate, free_gib=free_gib, p50_ms=p95 - 10, p95_ms=p95,
                  context=candidate.peak_context, gpu_name="NVIDIA GeForce RTX 5090")


class ReadBenchReportTest(unittest.TestCase):
    def test_uses_free_vram_after_warmup_and_latency_at_the_largest_context(self):
        result = autotune.read_bench_report(FP8, bench_report())
        self.assertIsNone(result.error)
        self.assertEqual((result.free_gib, result.p50_ms, result.p95_ms, result.context),
                         (12.7, 133.0, 146.0, 122880))

    def test_free_vram_is_the_minimum_of_warmup_peak_context_and_post_bench(self):
        for after_bench, at_peak, expected in ((9.4, 10.1, 9.4), (11.0, 8.2, 8.2), (None, None, 12.7)):
            report = bench_report()
            if after_bench is not None:
                report["checks"]["vram_audit"]["free_phys_after_bench_gib"] = after_bench
                report["checks"]["latency_profile"][0]["free_phys_gib"] = 1.0  # not the peak context
                report["checks"]["latency_profile"][1]["free_phys_gib"] = at_peak
            self.assertEqual(autotune.read_bench_report(FP8, report).free_gib, expected)

    def test_out_of_memory_is_an_error(self):
        report = bench_report(status="FAIL", vram="FAIL", rows=())
        report["checks"]["vram_audit"]["warnings"] = ["CRITICAL: CUDA OutOfMemoryError during model load"]
        self.assertIn("OutOfMemoryError", autotune.read_bench_report(BF16, report).error)

    def test_a_failed_zero_jit_or_golden_check_is_an_error(self):
        self.assertIn("zero_jit", autotune.read_bench_report(FP8, bench_report(zero_jit="FAIL")).error)
        self.assertIn("golden_fidelity", autotune.read_bench_report(FP8, bench_report(golden="FAIL")).error)


class ChoiceTest(unittest.TestCase):
    def test_sweep_stops_at_the_first_candidate_that_meets_both_targets(self):
        results = {BF16: measured(BF16, free_gib=10.9, p95=216.0), FP8: measured(FP8, free_gib=12.7, p95=146.0)}
        calls = []

        def run(candidate):
            calls.append(candidate)
            return results[candidate]

        swept = autotune.sweep(run, reserve_gib=6, budget_ms=170, log=lambda _line: None)
        self.assertEqual(calls, [BF16, FP8])
        self.assertEqual(autotune.choose(swept, 6, 170), (results[FP8], True))

    def test_without_room_for_the_reserve_the_fast_enough_one_with_most_free_vram_wins(self):
        results = [measured(FP8, free_gib=2.1), measured(FP8_64K, free_gib=3.0),
                   measured(FP8_32K_PINNED, free_gib=4.2, p95=180.0)]
        self.assertEqual(autotune.choose(results, 6, 170), (results[1], False))

    def test_when_nothing_is_fast_enough_the_fastest_wins(self):
        results = [measured(FP8, p95=260.0), measured(FP8_64K, p95=210.0)]
        self.assertEqual(autotune.choose(results, 6, 170), (results[1], False))

    def test_nothing_is_chosen_when_every_bench_failed(self):
        self.assertEqual(autotune.choose([Result(BF16, error="crash")], 6, 170), (None, False))

    def test_every_candidate_measures_a_context_that_fits_its_capacity(self):
        for candidate in autotune.CANDIDATES:
            self.assertLessEqual(candidate.peak_context + 1024, candidate.max_len)
        self.assertEqual(FP8.peak_context, 122880)  # sash.bench's default peak at MAX_LEN=131072


class BenchRunnerTest(unittest.TestCase):
    def test_runs_the_bench_with_the_candidate_settings_instead_of_inherited_ones(self):
        seen = {}

        def fake_run(cmd, env, **_kwargs):
            seen.update(cmd=cmd, env=env)
            Path(cmd[cmd.index("--json-out") + 1]).write_text(json.dumps(bench_report()), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(autotune.subprocess, "run", fake_run):
            result = autotune.bench_runner("/models/x", Path(tmp), {"MAX_LEN": "4096", "PATH": "/bin"})(BF16)
        self.assertEqual((seen["env"]["MAX_LEN"], seen["env"]["KV_CACHE_DTYPE"], seen["env"]["PATH"]),
                         ("131072", "bf16", "/bin"))
        self.assertIn("1024,122880", seen["cmd"])
        self.assertEqual(result.p95_ms, 146.0)

    def test_a_crash_without_report_is_an_error_with_the_last_output_line(self):
        def fake_run(cmd, env, **_kwargs):
            return subprocess.CompletedProcess(cmd, 1, "", "Traceback ...\nRuntimeError: No CUDA/ROCm GPU visible\n")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(autotune.subprocess, "run", fake_run):
            result = autotune.bench_runner("/models/x", Path(tmp), {})(FP8)
        self.assertEqual(result.error, "bench exited 1: RuntimeError: No CUDA/ROCm GPU visible")

    def test_a_truncated_or_malformed_report_is_an_error_not_a_crash(self):
        for text in ('{"checks": {"latency_pro', "[]", '{"checks": {"latency_profile": [{"context_tokens": 1}]}}'):
            def fake_run(cmd, env, **_kwargs):
                Path(cmd[cmd.index("--json-out") + 1]).write_text(text, encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(autotune.subprocess, "run", fake_run):
                result = autotune.bench_runner("/models/x", Path(tmp), {})(FP8)
            self.assertIn("unreadable bench report", result.error)


class SavedSettingsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.model = os.path.join(self.root, "model")
        os.mkdir(self.model)
        self.path = Path(self.root) / "tuned.json"
        self.env = {"MODEL_PATH": self.model, "CUDA_VISIBLE_DEVICES": "GPU-1"}
        record = autotune.make_record(measured(BF16, p95=160.0), True, self.model, self.env, 6.0, 200.0, 30.0)
        autotune.save_record(record, self.path)
        self.log = []

    def apply(self, env):
        return autotune.apply_saved_settings(env, self.path, log=self.log.append)

    def test_fills_unset_settings_and_keeps_explicit_ones(self):
        env = dict(self.env, MAX_LEN="32768")
        self.assertEqual(self.apply(env), {"KV_CACHE_DTYPE": "bf16", "PINNED_EMBED_OFFLOAD": "0"})
        self.assertEqual(env["MAX_LEN"], "32768")
        self.assertIn("kept your MAX_LEN", self.log[-1])

    def test_ignores_a_result_for_another_gpu_selection_or_model(self):
        for env in (dict(self.env, CUDA_VISIBLE_DEVICES="GPU-2"), dict(self.env, MODEL_PATH=self.root)):
            self.assertEqual(self.apply(env), {})
            self.assertNotIn("KV_CACHE_DTYPE", env)
        self.assertIn("rerun python -m sash.autotune", self.log[-1])

    def test_ignores_unknown_keys_and_unreadable_files(self):
        record = json.loads(self.path.read_text(encoding="utf-8"))
        record["settings"]["LD_PRELOAD"] = "/tmp/x.so"
        self.path.write_text(json.dumps(record), encoding="utf-8")
        env = dict(self.env)
        self.apply(env)
        self.assertNotIn("LD_PRELOAD", env)
        self.path.write_text("{", encoding="utf-8")
        self.assertEqual(self.apply(dict(self.env)), {})

    def test_is_skipped_for_tp2(self):
        env = dict(self.env, TP_SIZE="2")
        self.assertEqual(self.apply(env), {})
        self.assertEqual(env, dict(self.env, TP_SIZE="2"))
        self.assertIn("TP_SIZE=2", self.log[-1])
        self.assertEqual(self.apply(dict(self.env, TP_SIZE="two")), {})  # config.apply_defaults() reports it

    def test_ignores_malformed_fields_and_invalid_values_without_touching_the_environment(self):
        good = json.loads(self.path.read_text(encoding="utf-8"))
        for change in ({"settings": ["MAX_LEN"]}, {"settings": None}, {"targets": "met"}, {"identity": 3},
                       {"settings": dict(good["settings"], MAX_LEN="bad")},
                       {"settings": dict(good["settings"], MAX_LEN=[131072])},
                       {"settings": dict(good["settings"], KV_CACHE_DTYPE="fp4")},
                       {"settings": dict(good["settings"], PINNED_EMBED_OFFLOAD="maybe")},
                       # Integers that config accepts but this tool never writes.
                       {"settings": dict(good["settings"], MAX_LEN="-5")},
                       {"settings": dict(good["settings"], MAX_LEN=0)},
                       {"settings": dict(good["settings"], MAX_LEN="7")},
                       {"settings": dict(good["settings"], MAX_LEN=262144)},
                       {"settings": dict(good["settings"], PINNED_EMBED_OFFLOAD="2")}):
            with self.subTest(change=change):
                self.path.write_text(json.dumps(dict(good, **change)), encoding="utf-8")
                env = dict(self.env)
                self.assertEqual(self.apply(env), {})
                self.assertEqual(env, self.env)
                self.assertIn("ignoring", self.log[-1])
        for text in ("[1, 2]", '"x"', "null", "\ufffd\x00"):
            self.path.write_text(text, encoding="utf-8")
            self.assertEqual(self.apply(dict(self.env)), {})

    def test_the_model_path_is_compared_case_normalised(self):
        with mock.patch.object(autotune.os.path, "normcase", str.lower):
            self.assertEqual(autotune.identity(self.model.upper(), self.env),
                             autotune.identity(self.model.lower(), self.env))

    def test_a_missing_file_is_silent(self):
        self.path.unlink()
        self.assertEqual(self.apply(dict(self.env)), {})
        self.assertEqual(self.log, [])


class SavedModelPathTest(unittest.TestCase):
    def test_reads_the_path_install_sh_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "launch.env").write_text(
                "LUMINE_MODEL_PATH=/data/my\\ models/Lumine2\nLUMINE_CUDA_HOME=/usr/local/cuda-13.0\n",
                encoding="utf-8")
            self.assertEqual(autotune.saved_model_path(Path(tmp), "linux"), "/data/my models/Lumine2")

    def test_reads_the_path_install_ps1_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "windows").mkdir()
            Path(tmp, "windows", "launch.env").write_text('{"modelPath":"D:\\\\models\\\\Lumine2"}', encoding="utf-8")
            self.assertEqual(autotune.saved_model_path(Path(tmp), "win32"), "D:\\models\\Lumine2")

    def test_reads_a_path_bash_quoted_in_the_c_locale(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "launch.env").write_text("LUMINE_MODEL_PATH=$'/data/m\\303\\266dels x'\n", encoding="utf-8")
            self.assertEqual(autotune.saved_model_path(Path(tmp), "linux"), "/data/m\u00f6dels x")


class LaunchEnvironmentTest(unittest.TestCase):
    """The bench children must see what start.sh / start.ps1 give the server."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / ".install-cache"
        self.cache.mkdir()

    def launch(self, environ, launch_env=None, **kwargs):
        if launch_env is not None:
            (self.cache / "launch.env").write_text(launch_env, encoding="utf-8")
        return autotune.launch_environment(environ, root=self.root, platform="linux", **kwargs)

    def test_posix_cache_dirs_default_into_install_cache_and_explicit_ones_win(self):
        mine = str(self.root / "my-triton")
        env = self.launch({"TRITON_CACHE_DIR": mine, "HF_HOME": ""})
        self.assertEqual(env["TRITON_CACHE_DIR"], mine)
        for name, sub in (("XDG_CACHE_HOME", "xdg"), ("HF_HOME", "huggingface"), ("CUDA_CACHE_PATH", "cuda"),
                          ("TORCH_EXTENSIONS_DIR", "torch-extensions"), ("TMPDIR", "tmp")):
            self.assertEqual(env[name], str(self.cache / sub))
            self.assertTrue(os.path.isdir(env[name]))
        self.assertTrue(os.path.isdir(mine))
        self.assertEqual(env["PYTHONPATH"], str(self.root))
        self.assertNotIn("CUDA_HOME", env)  # start.sh only touches it when launch.env exists

    def test_posix_cuda_home_comes_from_launch_env_unless_set(self):
        saved = "LUMINE_MODEL_PATH=/m\nLUMINE_CUDA_HOME=/opt/cuda\\ 13\n"
        env = self.launch({"PATH": "/bin", "LD_LIBRARY_PATH": "/lib", "PYTHONPATH": "/p"}, saved)
        self.assertEqual((env["CUDA_HOME"], env["PATH"], env["LD_LIBRARY_PATH"], env["PYTHONPATH"]),
                         ("/opt/cuda 13", "/opt/cuda 13/bin:/bin", "/opt/cuda 13/lib64:/lib", f"{self.root}:/p"))
        self.assertNotIn("LUMINE_CUDA_HOME", env)  # sourced, never exported
        env = self.launch({"PATH": "/bin", "CUDA_HOME": "/mine"})
        self.assertEqual((env["CUDA_HOME"], env["PATH"], env["LD_LIBRARY_PATH"]), ("/mine", "/mine/bin:/bin", "/mine/lib64"))

    def test_posix_rocm_settings_are_exported_like_start_sh(self):
        saved = ("LUMINE_ROCM_PATH=/opt/rocm\nLUMINE_CC=gcc-13\nLUMINE_HSA_OVERRIDE_GFX_VERSION=11.0.0\n"
                 "LUMINE_HSA_ENABLE_DXG_DETECTION=1\nLUMINE_ROCPROFILER_REGISTER_ENABLED=0\n"
                 "LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1\n")
        environ = {"PATH": "/usr/bin:/mnt/c/Windows:/mnt/d:/mnt/data/bin", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
        env = self.launch(environ, saved, wsl=True)
        self.assertEqual(env["PATH"], "/opt/rocm/bin:/usr/bin:/mnt/data/bin")
        self.assertEqual({name: env[name] for name in (
            "ROCM_PATH", "LD_LIBRARY_PATH", "CC", "HSA_OVERRIDE_GFX_VERSION", "HSA_ENABLE_DXG_DETECTION",
            "ROCPROFILER_REGISTER_ENABLED", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "CUDA_HOME")}, {
            "ROCM_PATH": "/opt/rocm", "LD_LIBRARY_PATH": "/opt/rocm/lib", "CC": "gcc-13",
            "HSA_OVERRIDE_GFX_VERSION": "10.3.0", "HSA_ENABLE_DXG_DETECTION": "1",
            "ROCPROFILER_REGISTER_ENABLED": "0", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1", "CUDA_HOME": ""})
        self.assertEqual(self.launch(environ, wsl=False)["PATH"], "/opt/rocm/bin:" + environ["PATH"])

    def test_windows_caches_match_windows_runtime_ps1(self):
        for folder, relative in (("server", False), ("s\u00e9rv\u00e9r", True)):
            root = self.root / folder
            env = autotune.launch_environment({"HF_HOME": "D:\\hf", "PATH": "C:\\bin"}, root=root, platform="win32")
            tail = os.path.join(".install-cache", "windows", "triton")
            self.assertEqual(env["TRITON_CACHE_DIR"], tail if relative else os.path.join(str(root), tail))
            self.assertTrue(os.path.isdir(root / tail))
            self.assertEqual(env["XDG_CACHE_HOME"], os.path.join(str(root), ".install-cache", "windows", "xdg"))
            self.assertEqual((env["HF_HOME"], env["PATH"]), ("D:\\hf", "C:\\bin"))
            self.assertFalse({"TMPDIR", "PYTHONPATH", "CUDA_HOME"} & set(env))


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        self.send_response(self.server.status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args):
        pass


class ServerAnswersTest(unittest.TestCase):
    def serve(self, status):
        server = http.server.HTTPServer(("127.0.0.1", 0), Health)
        server.status, server.paths = status, []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_asks_the_port_directly_and_only_http_200_counts(self):
        proxy = self.serve(502)
        closed = self.serve(200)
        closed.shutdown()
        closed.server_close()
        proxies = {name: f"http://127.0.0.1:{proxy.server_port}" for name in ("http_proxy", "HTTP_PROXY")}
        with mock.patch.dict(os.environ, proxies):
            for name in ("no_proxy", "NO_PROXY"):
                os.environ.pop(name, None)
            self.assertTrue(autotune.server_answers(self.serve(200).server_port))
            self.assertFalse(autotune.server_answers(self.serve(404).server_port))
            self.assertFalse(autotune.server_answers(closed.server_port))  # a proxy's 502 is not a server
        self.assertEqual(proxy.paths, [])


class ArgumentsTest(unittest.TestCase):
    def test_rejects_targets_that_cannot_be_met_before_measuring(self):
        for argv in (["--headroom-ms", "200"], ["--target-ms", "nan"], ["--headroom-ms=-inf"],
                     ["--reserve-gib", "-1"], ["--reserve-gib", "inf"]):
            with self.subTest(argv=argv), mock.patch.object(autotune, "server_answers") as answers, \
                    mock.patch("sys.stderr"), self.assertRaises(SystemExit) as raised:
                autotune.main(["--model-path", "/models/x", *argv])
            self.assertEqual(raised.exception.code, 2)
            answers.assert_not_called()


if __name__ == "__main__":
    unittest.main()
