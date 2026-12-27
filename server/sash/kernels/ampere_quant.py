"""Ampere (SM80/SM86) INT8 (W8A16) and group-128 INT4 (W4A16) quantization & Triton kernels.

Designed to run Lumine 2 (Qwen3.5-9B + ViT + MTP) on NVIDIA Ampere GPUs (A100,
RTX 3090, RTX 3080 Ti) without FP8 hardware support:
  * Sensitive layers (Attn, GDN, ViT, MTP, lm_head, embed_tokens) use per-channel
    symmetric INT8 weights with BF16 activations (W8A16): L2-swizzled fused Triton
    GEMM for M >= 17 prefill/ViT and Split-K Triton GEMV for T <= 16 decode.
  * Bulk MLP layers (gate/up/down across 32 LLM layers) optionally use symmetric INT4
    with group_size=128 packed as uint8 [N, K // 2] + bfloat16 [N, K // 128] scales,
    quantized via Cholesky Inverse-Hessian GPTQ + MSE clipping.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUP_SIZE = 128
GROUP_BYTES = GROUP_SIZE // 2  # 64 bytes per 128-element INT4 group

# Persistent Split-K scratch buffers keyed by (split_k, m, n, device) for CUDA-graph safety.
_SPLITK_SCRATCH: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}
# Reusable BF16/FP16 weight unpack buffer for M > 16 prefill (max 24576 * 4096 * 2B = 201 MB).
_UNPACK_SCRATCH: dict[torch.device, torch.Tensor] = {}
_SM86_DEVICE_CACHE: dict[int, bool] = {}


def _is_sm86_device(device: torch.device) -> bool:
    """True on consumer GeForce Ampere (SM86) where FP16->FP16 Tensor Cores are 2x BF16->FP32."""
    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _SM86_DEVICE_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) == (8, 6)
        _SM86_DEVICE_CACHE[idx] = cached
    return cached

# Decode (N, K) -> (BLOCK_N, num_stages, num_warps, SPLIT_K) tuned for SM86 (80 SMs)
_INT8_DECODE_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (4096, 12288):  (64, 3, 4, 4),
    (4096, 4096):   (64, 3, 4, 4),
    (24576, 4096):  (64, 3, 4, 1),
    (12352, 4096):  (64, 3, 4, 2),
    (10240, 4096):  (64, 3, 4, 2),
    (4096, 8192):   (64, 3, 4, 4),
    (65536, 4096):  (64, 3, 4, 1),
    (248320, 4096): (64, 3, 4, 1),
}

_INT4_DECODE_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (4096, 12288):  (64, 3, 4, 4),
    (24576, 4096):  (64, 3, 4, 1),
    (12288, 4096):  (64, 3, 4, 2),
}


# ══════════════════════════════════════════════════════════════════════════════
# § 1  Packing, Unpacking, and Reference Quantizers (shared with Colab notebook)
# ══════════════════════════════════════════════════════════════════════════════

def pack_int4_g128(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values in [-8, 7] of shape [N, K] into uint8 [N, K // 2].

    Low nibble holds even K indices (k = 0, 2, ...); high nibble holds odd K indices.
    Values are offset-binary encoded as (q + 8) in [0, 15].
    """
    if q_int8.ndim != 2 or q_int8.shape[1] % GROUP_SIZE != 0:
        raise ValueError(f"Expected 2D tensor with K % {GROUP_SIZE} == 0, got {tuple(q_int8.shape)}")
    q_u4 = (q_int8.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    lo = q_u4[:, 0::2]
    hi = q_u4[:, 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_int4_g128(packed: torch.Tensor, scales: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Dequantize packed uint8 [N, K // 2] + scales [N, K // group_size] -> BF16 [N, K]."""
    n, k_half = packed.shape
    k = k_half * 2
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((lo, hi), dim=-1).reshape(n, k).to(torch.float32)
    s = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
    return (q * s).to(torch.bfloat16)


def quantize_int8_per_channel(
    w: torch.Tensor,
    *,
    chunk_rows: int = 16384,
    out_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization for [N, K] linear weights.

    Processes large tables (e.g. ``embed_tokens`` / ``lm_head``) in row chunks
    to keep transient FP32 peak VRAM under ~300 MB on 12 GB GPUs.
    """
    n, k = w.shape
    dst_dev = torch.device(out_device) if out_device is not None else w.device
    if n <= chunk_rows and dst_dev == w.device:
        if not torch.isfinite(w).all():
            raise ValueError("quantize_int8_per_channel: weight tensor contains inf/NaN")
        w_f = w.float()
        amax = w_f.abs().amax(dim=1).clamp(min=1e-12)
        scale = (amax / 127.0).to(torch.float32)
        q = torch.round(w_f / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return q.contiguous(), scale.contiguous()

    q_out = torch.empty((n, k), dtype=torch.int8, device=dst_dev)
    s_out = torch.empty((n,), dtype=torch.float32, device=dst_dev)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        chunk = w[start:end].to(device=dst_dev, dtype=torch.float32)
        if not torch.isfinite(chunk).all():
            raise ValueError("quantize_int8_per_channel: weight tensor contains inf/NaN")
        amax = chunk.abs().amax(dim=1).clamp(min=1e-12)
        scale = (amax / 127.0).to(torch.float32)
        q_out[start:end].copy_(torch.round(chunk / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8))
        s_out[start:end].copy_(scale)
        del chunk
    return q_out, s_out


def quantize_int8_embedding(
    w: torch.Tensor,
    *,
    chunk_rows: int = 16384,
    out_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization for [V, D] embedding tables."""
    q, scale = quantize_int8_per_channel(w, chunk_rows=chunk_rows, out_device=out_device)
    return q, scale.to(torch.bfloat16).contiguous()


def _best_group_scales_mse(w_group: torch.Tensor, mse_clip_steps: int = 20) -> torch.Tensor:
    """Find per-row symmetric INT4 scales [N] minimizing group reconstruction MSE.

    Uses symmetric quantization with qmax=7 (clamped to [-8, 7]) so unclipped
    values stay well-scaled without asymmetric zero-point overhead.
    """
    amax = w_group.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    best_scale = amax / 7.0
    if mse_clip_steps <= 1:
        return best_scale.squeeze(1)

    best_err = torch.full((w_group.shape[0],), float("inf"), dtype=torch.float32, device=w_group.device)
    for step in range(mse_clip_steps):
        frac = 1.0 - 0.30 * (step / (mse_clip_steps - 1))
        s = (amax * frac) / 7.0
        q = torch.round(w_group / s).clamp(-8, 7)
        err = ((q * s) - w_group).pow(2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better.unsqueeze(1), s, best_scale)
    return best_scale.squeeze(1)


def quantize_int4_g128_gptq(
    w: torch.Tensor,
    H: torch.Tensor | None = None,
    group_size: int = GROUP_SIZE,
    block_size: int = 128,
    damp_percent: float = 0.01,
    mse_clip_steps: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] linear weights to packed W4A16 group-128 using GPTQ (or RTN if H is None).

    Returns (packed_uint8 [N, K // 2], scales_bf16 [N, K // group_size]).
    """
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(f"Expected 2D weight with K % {group_size} == 0, got {tuple(w.shape)}")
    if not torch.isfinite(w).all():
        raise ValueError("quantize_int4_g128_gptq: weight tensor contains inf/NaN")

    n, k = w.shape
    num_groups = k // group_size
    W = w.detach().clone().to(torch.float32)

    if H is None:
        scales = torch.empty((n, num_groups), dtype=torch.bfloat16, device=w.device)
        q_all = torch.empty((n, k), dtype=torch.int8, device=w.device)
        for g in range(num_groups):
            c0, c1 = g * group_size, (g + 1) * group_size
            wg = W[:, c0:c1]
            s = _best_group_scales_mse(wg, mse_clip_steps=mse_clip_steps)
            q_all[:, c0:c1] = torch.round(wg / s.unsqueeze(1)).clamp(-8, 7).to(torch.int8)
            scales[:, g] = s.to(torch.bfloat16)
        return pack_int4_g128(q_all), scales.contiguous()

    H_work = H.detach().clone().to(device=w.device, dtype=torch.float32)
    if H_work.shape != (k, k):
        raise ValueError(f"Hessian shape {tuple(H_work.shape)} does not match weight K={k}")
    dead = torch.diag(H_work) == 0
    if dead.any():
        H_work[dead, dead] = 1.0
        W[:, dead] = 0.0

    diag_idx = torch.arange(k, device=w.device)
    base_damp = damp_percent * torch.mean(torch.diag(H_work)).clamp(min=1e-12)
    Hinv = None
    for mult in (1.0, 10.0, 100.0):
        H_try = H_work.clone()
        H_try[diag_idx, diag_idx] += base_damp * mult
        try:
            L = torch.linalg.cholesky(H_try)
            H_inv_full = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(H_inv_full, upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        raise RuntimeError("GPTQ Cholesky decomposition failed even after 100x dampening")

    Q = torch.empty((n, k), dtype=torch.int8, device=w.device)
    scales = torch.empty((n, num_groups), dtype=torch.bfloat16, device=w.device)

    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for j in range(count):
            col = i1 + j
            if col % group_size == 0:
                g_idx = col // group_size
                g_end = min(col + group_size, k)
                # Search MSE-optimal scale on the current compensated group weights
                if col >= i1 and g_end <= i2:
                    s_g = _best_group_scales_mse(W1[:, j : j + (g_end - col)], mse_clip_steps=mse_clip_steps)
                else:
                    s_g = _best_group_scales_mse(W[:, col:g_end], mse_clip_steps=mse_clip_steps)
                scales[:, g_idx] = s_g.to(torch.bfloat16)

            s_cur = scales[:, col // group_size].float()
            w_col = W1[:, j]
            d = Hinv1[j, j]
            q_col = torch.round(w_col / s_cur).clamp(-8, 7)
            Q[:, col] = q_col.to(torch.int8)
            err = (w_col - q_col * s_cur) / d
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
            Err1[:, j] = err

        if i2 < k:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return pack_int4_g128(Q), scales.contiguous()


# ══════════════════════════════════════════════════════════════════════════════
# § 2  Ampere INT8 Tensor Core W8A16 Fused Prefill GEMM (Prefill & ViT, M >= 17)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit(do_not_specialize=["M"])
def _int8w_bf16a_prefill_kernel(
    X_ptr, W_ptr, WS_ptr, BIAS_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """L2-swizzled 2D-tiled W8A16 GEMM for prefill & ViT without activation quantization."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn
    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        kmask = offs_k[None, :] < K
        x = tl.load(x_base + offs_k[None, :] * stride_xk, mask=mask_m[:, None] & kmask, other=0.0)
        w = tl.load(w_base + offs_k[None, :] * stride_wk, mask=mask_n[:, None] & kmask, other=0).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    ws = tl.load(WS_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
    acc = acc * ws[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _int8w_fp16acc_prefill_kernel(
    X_ptr, W_ptr, WS_ptr, BIAS_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """L2-swizzled segmented FP16->FP16->FP32 W8A16 GEMM for 2x SM86 Tensor Core throughput."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn
    # Keep quantized weights scaled to [-1, 1] inside the K=64 FP16 dot so inner products stay well-scaled.
    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        kmask = offs_k[None, :] < K
        x = tl.load(x_base + offs_k[None, :] * stride_xk, mask=mask_m[:, None] & kmask, other=0.0)
        x = tl.clamp(x.to(tl.float32), -65504.0, 65504.0).to(tl.float16)
        w = tl.load(w_base + offs_k[None, :] * stride_wk, mask=mask_n[:, None] & kmask, other=0).to(tl.float16) * 0.0078125
        tile = tl.dot(x, tl.trans(w), out_dtype=tl.float16)
        acc += tile.to(tl.float32)

    ws = tl.load(WS_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32) * 128.0
    acc = acc * ws[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


# ══════════════════════════════════════════════════════════════════════════════
# § 3  Ampere INT8 Decode GEMV / GEMM (M <= 16, CUDA-graph safe)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit(do_not_specialize=["M"])
def _int8w_bf16a_kernel(
    X_ptr, W_ptr, WS_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_per = tl.cdiv(K, SPLIT_K)
    k_per = ((k_per + BLOCK_K - 1) // BLOCK_K) * BLOCK_K
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn

    for k_off in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_base + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_base + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0,
        ).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    if SPLIT_K == 1:
        ws = tl.load(WS_ptr + offs_n, mask=offs_n < N, other=1.0)
        acc = acc * ws[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@triton.jit(do_not_specialize=["M"])
def _splitk_reduce_scale_kernel(
    Part_ptr, WS_ptr, Out_ptr,
    M, N,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * N) + m * N + offs_n, mask=mask, other=0.0)
    ws = tl.load(WS_ptr + offs_n, mask=mask, other=1.0)
    tl.store(Out_ptr + m * N + offs_n, (acc * ws).to(tl.bfloat16), mask=mask)


def int8w_bf16a_gemm(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8-weight x BF16-activation GEMM/GEMV for decode & fallback shapes."""
    orig = x.shape
    k = orig[-1]
    m = x.numel() // k
    n = w_int8.shape[0]
    assert w_int8.dtype == torch.int8 and w_int8.is_contiguous() and w_int8.shape[1] == k
    x2d = x.reshape(m, k).contiguous()
    ws = w_scale.reshape(-1)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

    bn, stages, warps, split_k = _INT8_DECODE_CONFIGS.get((n, k), (64, 3, 4, 1))
    bk = 128 if k % 128 == 0 else 64
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    if m > 16:
        split_k = 1

    grid_m = triton.cdiv(m, block_m)
    if split_k == 1:
        _int8w_bf16a_kernel[(triton.cdiv(n, bn), 1, grid_m)](
            x2d, w_int8, ws, out, m, n, k,
            x2d.stride(0), x2d.stride(1), w_int8.stride(0), w_int8.stride(1),
            BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1,
            num_stages=stages, num_warps=warps,
        )
    else:
        skey = (split_k, m, n, x.device)
        part = _SPLITK_SCRATCH.get(skey)
        if part is None:
            part = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
            _SPLITK_SCRATCH[skey] = part
        _int8w_bf16a_kernel[(triton.cdiv(n, bn), split_k, grid_m)](
            x2d, w_int8, ws, part, m, n, k,
            x2d.stride(0), x2d.stride(1), w_int8.stride(0), w_int8.stride(1),
            BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
            num_stages=stages, num_warps=warps,
        )
        _splitk_reduce_scale_kernel[(m, triton.cdiv(n, 256))](
            part, ws, out, m, n,
            SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
        )

    if bias is not None:
        out = out + bias
    return out.reshape(*orig[:-1], n)


def int8_linear_w8a8(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    fp16_accum: bool | None = None,
) -> torch.Tensor:
    """Ampere INT8 linear dispatch: W8A16 fused Triton prefill (M >= 17) + W8A16 decode (M <= 16).

    On GeForce SM86, uses segmented FP16-accum (K=64 promoted to FP32) for 2x Tensor Core
    throughput while preserving BF16 activations (zero outlier drift, zero scratch VRAM).
    Function name is preserved for API compatibility.
    """
    orig = x.shape
    k = orig[-1]
    m = x.numel() // k
    n = w_int8.shape[0]
    if m >= 17:
        assert w_int8.dtype == torch.int8 and w_int8.is_contiguous() and w_int8.shape[1] == k
        x2d = x.reshape(m, k).contiguous()
        ws = w_scale.reshape(-1)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        has_bias = bias is not None
        b_ptr = bias.reshape(-1) if has_bias else out
        use_fp16 = _is_sm86_device(x.device) if fp16_accum is None else fp16_accum
        if use_fp16:
            bm, bn, bk = 64, 128, 64
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _int8w_fp16acc_prefill_kernel[grid](
                x2d, w_int8, ws, b_ptr, out,
                m, n, k,
                x2d.stride(0), x2d.stride(1),
                w_int8.stride(0), w_int8.stride(1),
                out.stride(0), out.stride(1),
                HAS_BIAS=has_bias,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
                num_stages=3, num_warps=4,
            )
        else:
            bm, bn, bk = 64, 128, 32
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _int8w_bf16a_prefill_kernel[grid](
                x2d, w_int8, ws, b_ptr, out,
                m, n, k,
                x2d.stride(0), x2d.stride(1),
                w_int8.stride(0), w_int8.stride(1),
                out.stride(0), out.stride(1),
                HAS_BIAS=has_bias,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
                num_stages=4, num_warps=4,
            )
        return out.reshape(*orig[:-1], n)
    return int8w_bf16a_gemm(x, w_int8, w_scale, bias=bias)


# ══════════════════════════════════════════════════════════════════════════════
# § 4  Ampere W4A16 Group-128 Triton Kernels (Decode & Prefill, CUDA-graph safe)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit(do_not_specialize=["M"])
def _int4w_bf16a_decode_kernel(
    X_ptr, W_ptr, S_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Split-K W4A16 g128 GEMV/GEMM for M <= 16 using even/odd K split dot."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_groups = K // 128
    g_per = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * g_per
    g_end = tl.minimum(g_start + g_per, num_groups)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn
    s_base = S_ptr + offs_n * stride_sn
    offs_b = tl.arange(0, 64)

    for g in tl.range(g_start, g_end):
        kb = g * 64 + offs_b
        k_even = kb * 2
        k_odd = k_even + 1

        p = tl.load(w_base + kb[None, :] * stride_wk, mask=mask_n[:, None], other=0x88)
        sc = tl.load(s_base + g * stride_sk, mask=mask_n, other=1.0).to(tl.bfloat16)

        w_lo = ((p & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * sc[:, None]
        w_hi = (((p >> 4) & 0x0F).to(tl.int8) - 8).to(tl.bfloat16) * sc[:, None]

        x_even = tl.load(x_base + k_even[None, :] * stride_xk, mask=offs_m[:, None] < M, other=0.0)
        x_odd = tl.load(x_base + k_odd[None, :] * stride_xk, mask=offs_m[:, None] < M, other=0.0)

        acc = tl.dot(x_even, tl.trans(w_lo), acc=acc, out_dtype=tl.float32)
        acc = tl.dot(x_odd, tl.trans(w_hi), acc=acc, out_dtype=tl.float32)

    if SPLIT_K == 1:
        tl.store(
            Out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=(offs_m[:, None] < M) & mask_n[None, :],
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=(offs_m[:, None] < M) & mask_n[None, :],
        )


@triton.jit(do_not_specialize=["M"])
def _splitk_reduce_noscale_kernel(
    Part_ptr, Out_ptr,
    M, N,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * N) + m * N + offs_n, mask=mask, other=0.0)
    tl.store(Out_ptr + m * N + offs_n, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _unpack_int4_g128_to_bf16_kernel(
    W_ptr, S_ptr, Out_ptr,
    N,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_on, stride_ok,
    BLOCK_N: tl.constexpr,
    OUT_FP16: tl.constexpr = False,
):
    """Coalesced group-128 INT4 -> BF16/FP16 unpacker for fast prefill."""
    pid_n = tl.program_id(0)
    g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_b = tl.arange(0, 64)
    kb = g * 64 + offs_b

    p = tl.load(
        W_ptr + offs_n[:, None] * stride_wn + kb[None, :] * stride_wk,
        mask=mask_n[:, None],
        other=0x88,
    )
    out_tl = tl.float16 if OUT_FP16 else tl.bfloat16
    sc = tl.load(
        S_ptr + offs_n * stride_sn + g * stride_sk,
        mask=mask_n,
        other=1.0,
    ).to(out_tl)

    w_lo = ((p & 0x0F).to(tl.int8) - 8).to(out_tl) * sc[:, None]
    w_hi = (((p >> 4) & 0x0F).to(tl.int8) - 8).to(out_tl) * sc[:, None]
    w_128 = tl.interleave(w_lo, w_hi)

    offs_k = g * 128 + tl.arange(0, 128)
    tl.store(
        Out_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok,
        w_128,
        mask=mask_n[:, None],
    )


def _unpack_int4_g128_scratch(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 [N, K // 2] + bfloat16 [N, K // 128] into a reused BF16/FP16 [N, K] buffer."""
    n, k_half = w_packed.shape
    k = k_half * 2
    need = n * k
    dev = w_packed.device
    buf = _UNPACK_SCRATCH.get(dev)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        _UNPACK_SCRATCH[dev] = buf
    is_fp16 = out_dtype == torch.float16
    out = (buf.view(torch.float16) if is_fp16 else buf)[:need].view(n, k)
    bn = 16
    _unpack_int4_g128_to_bf16_kernel[(triton.cdiv(n, bn), k // GROUP_SIZE)](
        w_packed, w_scale, out, n,
        w_packed.stride(0), w_packed.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_N=bn,
        OUT_FP16=is_fp16,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=["M"])
def _fp16w_bf16a_fp16acc_gemm_kernel(
    X_ptr, W_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """L2-swizzled segmented FP16->FP16->FP32 GEMM for 2x SM86 Tensor Core throughput."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + offs_m[:, None] * stride_xm
    w_base = W_ptr + offs_n[:, None] * stride_wn
    for k_off in tl.range(0, K, BLOCK_K):
        offs_k = k_off + tl.arange(0, BLOCK_K)
        kmask = offs_k[None, :] < K
        x = tl.load(x_base + offs_k[None, :] * stride_xk, mask=mask_m[:, None] & kmask, other=0.0)
        x = tl.clamp(x.to(tl.float32), -65504.0, 65504.0).to(tl.float16)
        w = tl.load(w_base + offs_k[None, :] * stride_wk, mask=mask_n[:, None] & kmask, other=0.0)
        tile = tl.dot(x, tl.trans(w), out_dtype=tl.float16)
        acc += tile.to(tl.float32)

    tl.store(
        Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def int4w_bf16a_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    fp16_accum: bool | None = None,
) -> torch.Tensor:
    """W4A16 group-128 GEMM/GEMV for packed uint8 [N, K // 2] + scales [N, K // 128]."""
    orig = x.shape
    k = orig[-1]
    m = x.numel() // k
    n = w_packed.shape[0]
    assert w_packed.dtype == torch.uint8 and w_packed.is_contiguous()
    assert w_packed.shape[1] * 2 == k and k % GROUP_SIZE == 0
    assert w_scale.shape == (n, k // GROUP_SIZE) and w_scale.is_contiguous()

    x2d = x.reshape(m, k).contiguous()

    if m <= 16:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        bn, stages, warps, split_k = _INT4_DECODE_CONFIGS.get((n, k), (64, 3, 4, 1))
        if (k // GROUP_SIZE) < split_k:
            split_k = 1
        if split_k == 1:
            _int4w_bf16a_decode_kernel[(triton.cdiv(n, bn), 1)](
                x2d, w_packed, w_scale, out, m, n, k,
                x2d.stride(0), x2d.stride(1),
                w_packed.stride(0), w_packed.stride(1),
                w_scale.stride(0), w_scale.stride(1),
                BLOCK_M=16, BLOCK_N=bn, SPLIT_K=1,
                num_stages=stages, num_warps=warps,
            )
        else:
            skey = (split_k, m, n, x.device)
            part = _SPLITK_SCRATCH.get(skey)
            if part is None:
                part = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
                _SPLITK_SCRATCH[skey] = part
            _int4w_bf16a_decode_kernel[(triton.cdiv(n, bn), split_k)](
                x2d, w_packed, w_scale, part, m, n, k,
                x2d.stride(0), x2d.stride(1),
                w_packed.stride(0), w_packed.stride(1),
                w_scale.stride(0), w_scale.stride(1),
                BLOCK_M=16, BLOCK_N=bn, SPLIT_K=split_k,
                num_stages=stages, num_warps=warps,
            )
            _splitk_reduce_noscale_kernel[(m, triton.cdiv(n, 256))](
                part, out, m, n,
                SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
            )
    else:
        use_fp16 = _is_sm86_device(x.device) if fp16_accum is None else fp16_accum
        if use_fp16:
            w_fp16 = _unpack_int4_g128_scratch(w_packed, w_scale, out_dtype=torch.float16)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            bm, bn, bk = 64, 128, 64
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _fp16w_bf16a_fp16acc_gemm_kernel[grid](
                x2d, w_fp16, out,
                m, n, k,
                x2d.stride(0), x2d.stride(1),
                w_fp16.stride(0), w_fp16.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
                num_stages=3, num_warps=4,
            )
        else:
            w_bf16 = _unpack_int4_g128_scratch(w_packed, w_scale)
            out = torch.nn.functional.linear(x2d, w_bf16)

    return out.reshape(*orig[:-1], n)


# ══════════════════════════════════════════════════════════════════════════════
# § 5  INT8 Embedding Lookup & INT8 ViT Forward (Ampere SM86)
# ══════════════════════════════════════════════════════════════════════════════

class PinnedInt8Embedding:
    """Zero-copy pinned host INT8 embedding table (~1.0 GB saved from GPU VRAM).

    The GPU reads only the 1-4 requested rows (4-16 KB/step) directly over PCIe
    via cudaHostGetDevicePointer — bit-identical to GPU-resident INT8 and fully
    CUDA-graph compatible.
    """

    def __init__(self, q_cpu: torch.Tensor, s_cpu: torch.Tensor) -> None:
        from sash.kernels.pinned_embed import get_cuda_host_dev_ptr

        self.q_host = q_cpu.detach().to(device="cpu", dtype=torch.int8).contiguous().pin_memory()
        self.s_host = s_cpu.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
        self.vocab_size, self.hidden_size = self.q_host.shape
        self.q_dev_ptr = get_cuda_host_dev_ptr(self.q_host)
        self.s_dev_ptr = get_cuda_host_dev_ptr(self.s_host)
        if self.q_dev_ptr is None or self.s_dev_ptr is None:
            raise RuntimeError("cudaHostGetDevicePointer unavailable for pinned embed_tokens")

    @property
    def nbytes(self) -> int:
        return (
            self.q_host.numel() * self.q_host.element_size()
            + self.s_host.numel() * self.s_host.element_size()
        )


@triton.jit
def _embed_lookup_int8_pinned_kernel(
    Ids_ptr, Q_ptr, S_ptr, Out_ptr,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    idx = tl.load(Ids_ptr + tok).to(tl.int64)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    q_base = tl.cast(Q_ptr, tl.pointer_type(tl.int8))
    s_base = tl.cast(S_ptr, tl.pointer_type(tl.bfloat16))
    qv = tl.load(q_base + idx * D + cols, mask=mask, other=0).to(tl.bfloat16)
    sv = tl.load(s_base + idx)
    tl.store(Out_ptr + tok * D + cols, qv * sv, mask=mask)


def embed_lookup_int8(
    input_ids: torch.Tensor,
    embed_q: torch.Tensor | PinnedInt8Embedding,
    embed_s: torch.Tensor | None,
) -> torch.Tensor:
    """CUDA-graph-safe INT8 embedding gather + per-token BF16 scale."""
    if isinstance(embed_q, PinnedInt8Embedding):
        orig_shape = input_ids.shape
        flat_ids = input_ids.reshape(-1).contiguous()
        n_tok = flat_ids.numel()
        d = embed_q.hidden_size
        out = torch.empty((n_tok, d), dtype=torch.bfloat16, device=input_ids.device)
        if n_tok > 0:
            block = 1024
            _embed_lookup_int8_pinned_kernel[(n_tok, triton.cdiv(d, block))](
                flat_ids, embed_q.q_dev_ptr, embed_q.s_dev_ptr, out,
                D=d, BLOCK=block, num_warps=4,
            )
        return out.reshape(*orig_shape, d)
    q = embed_q[input_ids]
    s = embed_s[input_ids].unsqueeze(-1)
    return (q.to(torch.bfloat16) * s).contiguous()


@triton.jit
def _rms_norm_gated_bf16_kernel(
    O_ptr, Z_ptr, W_ptr, Out_ptr,
    stride_o_tok, stride_o_head,
    stride_z_tok, stride_z_head,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    tok = tl.program_id(0)
    h = tl.program_id(1)
    o_ptr = O_ptr + tok * stride_o_tok + h * stride_o_head
    z_ptr = Z_ptr + tok * stride_z_tok + h * stride_z_head
    out_p = Out_ptr + tok * (H * D) + h * D

    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    tl.store(out_p + cols, (normed * silu_z).to(tl.bfloat16), mask=mask)


def fused_rms_norm_gated_bf16(
    out: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """Per-head RMSNorm(out) * w * silu(z) in BF16 for arbitrary token count."""
    tokens, H, D = out.shape
    res = torch.empty((tokens, H * D), dtype=torch.bfloat16, device=out.device)
    BLOCK = triton.next_power_of_2(D)
    _rms_norm_gated_bf16_kernel[(tokens, H)](
        out, z, w, res,
        out.stride(0), out.stride(1),
        z.stride(0), z.stride(1),
        H=H, D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return res


def vit_blocks_forward_int8(
    xi: torch.Tensor,
    vit_w,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Execute the 27-layer ViT encoder using W8A16 INT8 linear projections + FA2."""
    import torch.nn.functional as F
    from sash.kernels.attention_backend import flash_attn_func
    from sash.kernels.kernels import fused_add_bias_, fused_vit_qkv_bias_rope

    N = xi.shape[0]
    for vb in vit_w.blocks:
        h = F.layer_norm(xi, [vit_w.hidden], vb.n1w, vb.n1b)
        qkv_raw = int8_linear_w8a8(h, vb.qkv_q8, vb.qkv_s8)
        q, k, v = fused_vit_qkv_bias_rope(qkv_raw, vb.qkv_b, cos, sin, vit_w.heads)
        attn = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
        proj_out = int8_linear_w8a8(attn.reshape(N, -1), vb.proj_q8, vb.proj_s8)
        fused_add_bias_(xi, proj_out, vb.proj_b)

        h2 = F.layer_norm(xi, [vit_w.hidden], vb.n2w, vb.n2b)
        fc1_out = F.gelu(int8_linear_w8a8(h2, vb.fc1_q8, vb.fc1_s8, bias=vb.fc1_b), approximate="tanh")
        fc2_out = int8_linear_w8a8(fc1_out, vb.fc2_q8, vb.fc2_s8)
        fused_add_bias_(xi, fc2_out, vb.fc2_b)
    return xi
