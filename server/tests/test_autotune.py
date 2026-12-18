"""CPU tests for sash.autotune: reading bench reports, choosing a setting, applying a saved one."""
import json
import os
import subprocess
import tempfile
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


if __name__ == "__main__":
    unittest.main()
