"""CPU unit tests for the self-contained hardware & PR verification suite (sash.bench)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import bench


class BenchHelperTests(unittest.TestCase):
    def test_parse_token_budget(self):
        self.assertIsNone(bench.parse_token_budget(None))
        self.assertIsNone(bench.parse_token_budget(""))
        self.assertEqual(bench.parse_token_budget(32768), 32768)
        self.assertEqual(bench.parse_token_budget("32k"), 32768)
        self.assertEqual(bench.parse_token_budget("120K"), 122880)
        self.assertEqual(bench.parse_token_budget("1m"), 1048576)
        with self.assertRaises(ValueError):
            bench.parse_token_budget("0")
        with self.assertRaises(ValueError):
            bench.parse_token_budget("-8k")

    def test_select_contexts_by_vram_and_budget(self):
        gib = 1024 ** 3
        self.assertEqual(bench.select_contexts(16 * gib), [1024, 32768])
        self.assertEqual(bench.select_contexts(12 * gib), [1024, 32768])
        self.assertEqual(bench.select_contexts(24 * gib), [1024, 32768, 122880])
        self.assertEqual(bench.select_contexts(32 * gib), [1024, 32768, 122880])
        self.assertEqual(
            bench.select_contexts(16 * gib, contexts_arg="1024,16384,65536"),
            [1024, 16384, 65536],
        )
        self.assertEqual(
            bench.select_contexts(24 * gib, sash_budget="32k"),
            [1024, 31744],
        )
        self.assertEqual(
            bench.select_contexts(24 * gib, max_len=65536),
            [1024, 32768, 64512],
        )

    def test_bundled_fixture_frames(self):
        frames = bench.load_fixture_frames()
        self.assertEqual(len(frames), 3)
        total_bytes = 0
        for name, raw, sha in frames:
            self.assertEqual(raw[:2], b"\xff\xd8", f"{name} must be JPEG")
            self.assertEqual(len(sha), 64)
            total_bytes += len(raw)
            with Image.open(bench.BENCH_ASSETS_DIR / name) as im:
                self.assertEqual(im.size, (1280, 720))
                self.assertEqual(im.mode, "RGB")
        self.assertLessEqual(total_bytes, 250 * 1024, f"Fixture frames too large: {total_bytes} bytes")

    def test_system_prompt_deterministic(self):
        p1 = bench.build_bench_system_prompt()
        p2 = bench.build_bench_system_prompt()
        self.assertEqual(p1, p2)
        self.assertNotIn("<thinking_mode>", p1)
        self.assertNotIn("<instruction>", p1)
        self.assertIn(bench.BENCH_THINKING_MODE, p1)
        self.assertIn(bench.BENCH_INSTRUCTION, p1)

    def test_golden_fidelity_thresholds(self):
        rng = np.random.default_rng(42)
        vocab = 1024
        ref_logits = rng.normal(0.0, 2.0, size=vocab)
        ref_logits[17] = 14.0
        ref_logits[42] = 9.0
        mx = float(np.max(ref_logits))
        lse = mx + math.log(float(np.sum(np.exp(ref_logits - mx))))
        top16 = np.argsort(ref_logits)[-16:][::-1].tolist()
        probes = [5, 100, 300, 700]
        vit_ref = np.linspace(-1.0, 1.0, 64)

        golden = {
            "vocab_size": vocab,
            "logsumexp_full": lse,
            "top16_ids": top16,
            "top16_logits": [float(ref_logits[i]) for i in top16],
            "probe_ids": probes,
            "probe_logits": [float(ref_logits[i]) for i in probes],
            "vit_l2_norm": 123.45,
            "vit_checksum_values": vit_ref.tolist(),
        }

        exact = bench.evaluate_golden_fidelity(
            ref_logits + rng.normal(0.0, 0.01, size=vocab),
            golden,
            cand_vit_norm=123.5,
            cand_vit_slice=vit_ref + 1e-3,
        )
        self.assertEqual(exact["status"], "PASS")
        self.assertGreaterEqual(exact["cosine_similarity"], bench.COS_PASS_THRESHOLD)
        self.assertLessEqual(exact["kl_div"], bench.KL_PASS_THRESHOLD)
        self.assertTrue(exact["top1_match"])
        self.assertGreaterEqual(exact["top5_overlap"], 0.8)

        # Moderate perturbation (0.98 <= cos < 0.995) -> WARN
        noisy = ref_logits.copy()
        noisy[probes] += 2.2
        warn = bench.evaluate_golden_fidelity(noisy, golden)
        self.assertIn(warn["status"], ("WARN", "FAIL"))
        if 0.98 <= warn["cosine_similarity"] < 0.995:
            self.assertEqual(warn["status"], "WARN")

        # Severely corrupted logits -> FAIL
        broken = rng.normal(0.0, 3.0, size=vocab)
        fail = bench.evaluate_golden_fidelity(broken, golden)
        self.assertEqual(fail["status"], "FAIL")
        self.assertLess(fail["cosine_similarity"], bench.COS_WARN_THRESHOLD)

        # Constant negative garbage logits must FAIL (catches uncentered cosine loophole)
        const_neg = np.full(vocab, -30.0, dtype=np.float64)
        const_res = bench.evaluate_golden_fidelity(const_neg, golden)
        self.assertEqual(const_res["status"], "FAIL")
        self.assertLess(const_res["cosine_similarity"], bench.COS_WARN_THRESHOLD)

        # NaN logits -> FAIL
        nan_logits = ref_logits.copy()
        nan_logits[0] = np.nan
        self.assertEqual(bench.evaluate_golden_fidelity(nan_logits, golden)["status"], "FAIL")

        # Vocab mismatch -> SKIP
        self.assertEqual(bench.evaluate_golden_fidelity(ref_logits[:512], golden)["status"], "SKIP")

        # Checkpoint weight fingerprint mismatch -> SKIP (e.g. Lumine2-EN vs Lumine2)
        golden_fp = {**golden, "weight_fingerprint": "aaaa" * 16}
        fp_skip = bench.evaluate_golden_fidelity(
            ref_logits, golden_fp, cand_weight_fingerprint="bbbb" * 16
        )
        self.assertEqual(fp_skip["status"], "SKIP")
        self.assertIn("fingerprint", fp_skip["reason"].lower())

    def test_measure_mtp_hop_skips_tp2_to_avoid_deadlock(self):
        from types import SimpleNamespace

        class _BoomGraph:
            def replay(self):
                raise AssertionError("mtp_graph.replay() must not be called standalone under TP2")

        ex_tp2 = SimpleNamespace(mtp_graph=_BoomGraph(), tp_size=2, _tp2_coord=object())
        self.assertIsNone(bench._measure_mtp_hop_ms(ex_tp2, SimpleNamespace(rope_pos=10)))

    def test_vram_audit_wddm_spill_and_cpu_tensors(self):
        gib = 1024 ** 3
        ok = bench.evaluate_vram_audit(22 * gib, 24 * gib, 16 * gib, [], is_windows_wddm=True)
        self.assertEqual(ok["status"], "PASS")
        self.assertFalse(ok["silent_paging_detected"])
        self.assertEqual(ok["warnings"], [])

        spill = bench.evaluate_vram_audit(14 * gib, 16 * gib, 15 * gib, [], is_windows_wddm=True)
        self.assertEqual(spill["status"], "FAIL")
        self.assertTrue(spill["silent_paging_detected"])
        self.assertTrue(any("WDDM" in w and "CRITICAL" in w for w in spill["warnings"]))

        cpu_fail = bench.evaluate_vram_audit(22 * gib, 24 * gib, 12 * gib, ["weights.embed:cpu[10,10]"])
        self.assertEqual(cpu_fail["status"], "FAIL")
        self.assertEqual(cpu_fail["cpu_or_meta_tensor_count"], 1)

    def test_latency_warnings_and_markdown_report(self):
        dispatch = {
            "vit_attn_backend": "fa2",
            "llm_prefill_attn_backend": "triton_fp8_paged_prefill",
            "main_decode_attn_backend": "fused_decode_attn_fp8_paged (nsplit=32)",
            "mtp_decode_attn_backend": "fa2",
            "kv_cache_backend": "paged_fp8",
            "fp8_gemm_path": "unfused_dequant (SM89 scalar FP8 path NOT active!)",
            "causal_conv1d_path": "triton_fallback",
            "cuda_graphs": {"vit": False, "decode": False, "unified_decode": False},
            "tp_comms_path": "single-GPU (TP=1)",
        }
        ctx_results = [
            {
                "context_tokens": 32768,
                "mtp_hop_ms": 0.82,
                "free_phys_gib": 4.0,
                "peak_reserved_gib": 14.0,
                "action": {
                    "turns": 20,
                    "vit_prefill_ms": {"mean": 18.0, "p50": 18.0, "p95": 19.0, "p99": 20.0},
                    "llm_prefill_ms": {"mean": 90.0, "p50": 90.0, "p95": 95.0, "p99": 96.0},
                    "decode_ms": {"mean": 80.0, "p50": 80.0, "p95": 85.0, "p99": 88.0},
                    "decode_norm20_ms": {"mean": 110.0, "p50": 110.0, "p95": 120.0, "p99": 125.0},
                    "host_ms": {"mean": 5.0, "p50": 5.0, "p95": 6.0, "p99": 7.0},
                    "e2e_ms": {"mean": 193.0, "p50": 193.0, "p95": 205.0, "p99": 211.0},
                    "e2e_norm20_ms": {"mean": 223.0, "p50": 223.0, "p95": 240.0, "p99": 248.0},
                    "steps_mean": 5.0,
                    "emitted_tokens_mean": 14.5,
                    "accepted_tok_per_step": 2.9,
                },
                "reasoning": {
                    "turns": 5,
                    "vit_prefill_ms": {"mean": 18.0, "p50": 18.0, "p95": 19.0, "p99": 20.0},
                    "llm_prefill_ms": {"mean": 90.0, "p50": 90.0, "p95": 95.0, "p99": 96.0},
                    "decode_ms": {"mean": 180.0, "p50": 180.0, "p95": 190.0, "p99": 195.0},
                    "ms_per_tok": {"mean": 4.2, "p50": 4.2, "p95": 4.5, "p99": 4.6},
                    "host_ms": {"mean": 5.0, "p50": 5.0, "p95": 6.0, "p99": 7.0},
                    "e2e_ms": {"mean": 293.0, "p50": 293.0, "p95": 310.0, "p99": 318.0},
                    "steps_mean": 18.0,
                    "emitted_tokens_mean": 43.0,
                    "accepted_tok_per_step": 2.39,
                },
            }
        ]
        warns = bench.evaluate_latency_warnings(dispatch, ctx_results)
        self.assertTrue(any("CUDA_GRAPHS == 0" in w for w in warns))
        self.assertTrue(any("MTP attn" in w for w in warns))
        self.assertTrue(any("norm20_p95" in w and "--sash-budget 32k" in w for w in warns))
        self.assertTrue(any("unfused dequant" in w for w in warns))

        report = {
            "schema": bench.SCHEMA_VERSION,
            "overall_status": "WARN",
            "duration_s": 42.3,
            "environment": {
                "os": "Windows (WDDM)",
                "gpu_name": "RTX 4080",
                "sm_arch": "SM89",
                "sm_count": 76,
                "pcie_link": "Gen4 x16",
                "driver_version": "566.03",
                "cuda_version": "13.0",
                "torch_version": "2.12.0",
                "triton_version": "3.7.0",
                "python": "3.13.0",
                "cpu": {"clock_ghz": 3.8, "governor": None, "dispatch_kops_per_ms": 20.0},
            },
            "kernel_dispatch": dispatch,
            "checks": {
                "vram_audit": {
                    "status": "PASS",
                    "total_phys_gib": 16.0,
                    "free_phys_before_gib": 14.5,
                    "peak_reserved_gib": 13.8,
                    "cpu_or_meta_tensor_count": 0,
                },
                "zero_jit": {
                    "status": "PASS",
                    "warmup_specializations": 95,
                    "post_warmup_jit_compiles": 0,
                    "post_warmup_new_specializations": 0,
                },
                "golden_fidelity": {
                    "status": "PASS",
                    "cosine_similarity": 0.99991,
                    "kl_div": 0.00012,
                    "max_abs_diff": 0.041,
                    "top1_match": True,
                    "top5_overlap": 1.0,
                    "vit_cosine_similarity": 0.99998,
                },
                "latency_profile": ctx_results,
            },
            "warnings": warns,
        }
        md = bench.format_markdown_report(report)
        self.assertIn("### SASH Hardware & PR Verification Report", md)
        self.assertIn("#### Kernel Dispatch", md)
        self.assertIn("#### Diagnostic Audits", md)
        self.assertIn("#### 4-Part Stage Latency Profile", md)
        self.assertIn("32K", md)
        self.assertIn("--sash-budget 32k", md)
        parsed = json.loads(json.dumps(report))
        self.assertEqual(parsed["schema"], bench.SCHEMA_VERSION)

    def test_golden_ref_asset_schema(self):
        self.assertTrue(
            bench.GOLDEN_REF_PATH.is_file(),
            "golden_ref.json must be bundled under sash/bench_assets/",
        )
        self.assertLess(bench.GOLDEN_REF_PATH.stat().st_size, 16 * 1024)
        ref = json.loads(bench.GOLDEN_REF_PATH.read_text(encoding="utf-8"))
        self.assertEqual(ref["schema"], "sash_golden_ref_v1")
        self.assertEqual(len(ref["top16_ids"]), 16)
        self.assertEqual(len(ref["top16_logits"]), 16)
        self.assertEqual(len(ref["vit_checksum_values"]), 64)
        self.assertGreater(ref["vit_l2_norm"], 0)
        self.assertGreater(ref["vocab_size"], 0)

    def test_pinned_embed_weight_audit_and_fingerprint(self):
        import torch
        from types import SimpleNamespace

        class PinnedBF16Embedding:
            def __init__(self, t, dev_ptr):
                self.weight_host = t
                self.dev_ptr = dev_ptr

        w_raw = torch.linspace(-1.0, 1.0, 1024, dtype=torch.bfloat16).reshape(32, 32)
        fp_direct = bench._compute_weight_fingerprint(SimpleNamespace(embed=w_raw))
        pinned = PinnedBF16Embedding(w_raw, dev_ptr=0x12345678)
        w_obj = SimpleNamespace(embed=pinned)
        self.assertEqual(bench.audit_weight_devices(w_obj), [])
        self.assertEqual(bench._compute_weight_fingerprint(w_obj), fp_direct)

        # Unmapped pinned container (dev_ptr=None) must still flag CPU tensor
        broken = PinnedBF16Embedding(w_raw, dev_ptr=None)
        self.assertEqual(len(bench.audit_weight_devices(SimpleNamespace(embed=broken))), 1)

    def test_inspect_kernel_dispatch_recognizes_sm89_rowwise_and_ampere(self):
        from types import SimpleNamespace

        arch89 = SimpleNamespace(capability=(8, 9), is_sm90=False, vit_fp8_opt=False, fused_fp8_decode=False)
        kv_b = SimpleNamespace(kind="paged_fp8", uses_sm120_prefill=False, uses_triton_fp8_prefill=True, nsplit=32)
        dummy_fn = SimpleNamespace(__module__="sash.kernels.attention_portable")
        ex = SimpleNamespace(
            arch=arch89, kv_backend=kv_b, w=SimpleNamespace(vit=None, use_ampere_quant=False),
            graph=object(), mtp_graph=object(), _use_unified_step_graph=False, tp_size=1, action_grammar=None,
        )
        eng = SimpleNamespace(
            ATTENTION_BACKEND="portable", flash_attn_func=dummy_fn, flash_attn_with_kvcache=dummy_fn,
            causal_conv1d_fn=dummy_fn, _ROWWISE_FP8=True, _USE_FAST_ACCUM=False,
            _SM89_ROWWISE_FAST_ACCUM=True, _USE_SM89_FP16_ACCUM=False, _SUPPORTS_FP8_MM=True,
            _use_tens_f32_fp8=lambda m, k, n: False,
        )
        d = bench.inspect_kernel_dispatch(ex, eng)
        self.assertIn("sm89_rowwise_bf16", d["fp8_gemm_path"])
        self.assertNotIn("unfused_dequant", d["fp8_gemm_path"])

        ex_amp = SimpleNamespace(
            arch=arch89, kv_backend=kv_b, w=SimpleNamespace(vit=None, use_ampere_quant=True),
            graph=object(), mtp_graph=object(), _use_unified_step_graph=False, tp_size=1, action_grammar=None,
        )
        d_amp = bench.inspect_kernel_dispatch(ex_amp, eng)
        self.assertIn("ampere_quant", d_amp["fp8_gemm_path"])


if __name__ == "__main__":
    unittest.main()
