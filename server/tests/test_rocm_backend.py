"""Unit and GPU tests for AMD ROCm / portable SDPA + Triton + conv1d backends."""
from pathlib import Path
import sys
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash.kernels.conv1d_backend import _torch_causal_conv1d_fn
from sash.kernels.sdpa_attn import (
    flash_attn_func,
    flash_attn_with_kvcache,
    prefill_attn_fp8_paged,
)
from sash.kernels import paged_kv as pkv


def _ref_br_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    B, T_q, QH, D = q.shape
    T_k = k.shape[1]
    KVH = k.shape[2]
    rep = QH // KVH
    qf = q.transpose(1, 2).float()
    kf = k.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    vf = v.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (D ** -0.5)
    if causal:
        offset = T_k - T_q
        q_pos = torch.arange(T_q, device=q.device)[:, None]
        k_pos = torch.arange(T_k, device=q.device)[None, :]
        mask = k_pos <= (offset + q_pos)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2)


class ROCmBackendTests(unittest.TestCase):
    def test_torch_causal_conv1d_matches_reference(self):
        torch.manual_seed(0)
        B, D, L, W = 1, 32, 17, 4
        x = torch.randn(B, D, L, dtype=torch.bfloat16)
        w = torch.randn(D, W, dtype=torch.bfloat16)
        init = torch.randn(B, D, W - 1, dtype=torch.bfloat16)
        actual = _torch_causal_conv1d_fn(x, w, activation="silu", initial_states=init)
        x_cat = torch.cat([init, x], dim=-1)
        expected = F.silu(F.conv1d(x_cat, w.unsqueeze(1), groups=D))
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    @torch.inference_mode()
    def test_sdpa_br_causal_prefill_matches_fp32_reference(self):
        torch.manual_seed(1)
        for T_q, T_k, QH, KVH, D in (
            (16, 16, 16, 4, 256),
            (37, 193, 16, 4, 256),
            (1, 129, 16, 4, 256),
            (64, 64, 16, 16, 72),
        ):
            with self.subTest(T_q=T_q, T_k=T_k, D=D):
                q = torch.randn(1, T_q, QH, D, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(1, T_k, KVH, D, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(1, T_k, KVH, D, device="cuda", dtype=torch.bfloat16)
                causal = (D == 256)
                actual = flash_attn_func(q, k, v, causal=causal)
                ref = _ref_br_causal_attn(q, k, v, causal=causal)
                torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    @torch.inference_mode()
    def test_paged_fp8_prefill_matches_fp32_reference(self):
        torch.manual_seed(2)
        kv_start, T_q = 173, 45
        end = kv_start + T_q
        QH, KVH, D = 16, 4, 256
        k_all = torch.randn(1, end, KVH, D, device="cuda", dtype=torch.bfloat16)
        v_all = torch.randn(1, end, KVH, D, device="cuda", dtype=torch.bfloat16)
        k_fp8 = k_all.to(torch.float8_e4m3fn)
        v_fp8 = v_all.to(torch.float8_e4m3fn)
        kpool = pkv.alloc_paged_pool(512, KVH, D, torch.float8_e4m3fn, "cuda")
        vpool = pkv.alloc_paged_pool(512, KVH, D, torch.float8_e4m3fn, "cuda")
        fi = pkv._tok_flat(0, end, KVH, pkv.PAGE_SIZE, "cuda")
        pkv.paged_append(kpool, None, k_fp8[0], fi=fi)
        pkv.paged_append(vpool, None, v_fp8[0], fi=fi)
        q = torch.randn(1, T_q, QH, D, device="cuda", dtype=torch.bfloat16)
        actual = prefill_attn_fp8_paged(q, kpool, vpool, kv_start, D ** -0.5)
        ref = _ref_br_causal_attn(q, k_fp8.to(torch.bfloat16), v_fp8.to(torch.bfloat16), causal=True)
        torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    @torch.inference_mode()
    def test_kvcache_attn_decode_and_large_prefill_graph_safe(self):
        torch.manual_seed(3)
        QH, KVH, D = 16, 4, 256
        kc = torch.zeros(1, 512, KVH, D, device="cuda", dtype=torch.bfloat16)
        vc = torch.zeros(1, 512, KVH, D, device="cuda", dtype=torch.bfloat16)
        # Large T prefill path (e.g. MTP local prefill)
        q_pf = torch.randn(1, 80, QH, D, device="cuda", dtype=torch.bfloat16)
        k_pf = torch.randn(1, 80, KVH, D, device="cuda", dtype=torch.bfloat16)
        v_pf = torch.randn(1, 80, KVH, D, device="cuda", dtype=torch.bfloat16)
        seq0 = torch.tensor([0], device="cuda", dtype=torch.int32)
        out_pf = flash_attn_with_kvcache(q_pf, kc, vc, k=k_pf, v=v_pf, cache_seqlens=seq0, causal=True)
        ref_pf = _ref_br_causal_attn(q_pf, k_pf, v_pf, causal=True)
        torch.testing.assert_close(out_pf.float(), ref_pf, atol=0.02, rtol=0.02)

        # Decode inside CUDA/HIP graph
        q_dec = torch.randn(1, 4, QH, D, device="cuda", dtype=torch.bfloat16)
        k_dec = torch.randn(1, 4, KVH, D, device="cuda", dtype=torch.bfloat16)
        v_dec = torch.randn(1, 4, KVH, D, device="cuda", dtype=torch.bfloat16)
        seq = torch.tensor([80], device="cuda", dtype=torch.int32)
        # Warmup before capture
        _ = flash_attn_with_kvcache(q_dec, kc, vc, k=k_dec, v=v_dec, cache_seqlens=seq, causal=True)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            _ = flash_attn_with_kvcache(q_dec, kc, vc, k=k_dec, v=v_dec, cache_seqlens=seq, causal=True)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out_dec = flash_attn_with_kvcache(q_dec, kc, vc, k=k_dec, v=v_dec, cache_seqlens=seq, causal=True)
        g.replay()
        torch.cuda.synchronize()
        ref_dec = _ref_br_causal_attn(q_dec, kc[:, :84], vc[:, :84], causal=True)
        torch.testing.assert_close(out_dec.float(), ref_dec, atol=0.02, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
