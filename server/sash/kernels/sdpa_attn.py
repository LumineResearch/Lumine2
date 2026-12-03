"""Portable PyTorch SDPA + Triton FlashAttention backend (for AMD ROCm and generic GPUs).

Implements the exact FlashAttention-2 interface expected by SASH:
  * `flash_attn_func(q, k, v, causal=False, softmax_scale=None)`
    - Handles both `T_q == T_k` (via PyTorch SDPA / AOTriton) and bottom-right causal
      chunked prefill `1 < T_q < T_k` (via O(1)-memory Triton FlashAttention).
  * `flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, causal=False, softmax_scale=None)`
    - 100% CUDA/HIP Graph safe (zero host syncs; reads `cache_seqlens` on device).
  * `prefill_attn_fp8_paged(q, kpool, vpool, kv_start, sm_scale)`
    - Direct paged-HND FP8 KV prefill without materializing a contiguous BF16 KV copy.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Graph-safe contiguous KV cache append
# ---------------------------------------------------------------------------

@triton.jit
def _kv_cache_append_kernel(
    KC, VC, K_NEW, V_NEW, SEQLENS,
    skc_b, skc_t, skc_h,
    svc_b, svc_t, svc_h,
    skn_b, skn_t, skn_h,
    svn_b, svn_t, svn_h,
    T: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0)
    h = tl.program_id(1)
    b = bt // T
    t = bt % T
    pos = tl.load(SEQLENS + b).to(tl.int32)
    dst_t = pos + t
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    k_val = tl.load(K_NEW + b * skn_b + t * skn_t + h * skn_h + d, mask=mask, other=0.0)
    v_val = tl.load(V_NEW + b * svn_b + t * svn_t + h * svn_h + d, mask=mask, other=0.0)
    tl.store(KC + b * skc_b + dst_t * skc_t + h * skc_h + d, k_val, mask=mask)
    tl.store(VC + b * svc_b + dst_t * svc_t + h * svc_h + d, v_val, mask=mask)


def kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> None:
    """Graph-safe append of k_new/v_new [B, T, KVH, D] at cache_seqlens [B]."""
    B, T, KVH, D = k_new.shape
    BLOCK_D = triton.next_power_of_2(D)
    _kv_cache_append_kernel[(B * T, KVH)](
        k_cache, v_cache, k_new, v_new, cache_seqlens,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        k_new.stride(0), k_new.stride(1), k_new.stride(2),
        v_new.stride(0), v_new.stride(1), v_new.stride(2),
        T=T, D=D, BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )


# ---------------------------------------------------------------------------
# Bottom-right causal FlashAttention-2 prefill (contiguous KV, O(1) memory)
# ---------------------------------------------------------------------------

@triton.jit
def _br_causal_prefill_kernel(
    Q, K, V, O, KV_LEN_PTR,
    sq_b, sq_t, sq_h,
    sk_b, sk_t, sk_h,
    sv_b, sv_t, sv_h,
    so_b, so_t, so_h,
    T_q, T_k_static,
    SCALE,
    QH: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr, HAS_KV_LEN_PTR: tl.constexpr,
):
    m_blk = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // QH
    qh = bh % QH
    kvh = qh // (QH // KVH)

    if HAS_KV_LEN_PTR:
        total_k = tl.load(KV_LEN_PTR + b).to(tl.int32) + T_q
    else:
        total_k = T_k_static

    m0 = m_blk * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < T_q
    mask_d = offs_d < D

    q_base = Q + b * sq_b + qh * sq_h
    q = tl.load(
        q_base + offs_m[:, None] * sq_t + offs_d[None, :],
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )

    k_base = K + b * sk_b + kvh * sk_h
    v_base = V + b * sv_b + kvh * sv_h

    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    offset = total_k - T_q
    if CAUSAL:
        k_limit = tl.minimum(total_k, offset + m0 + BLOCK_M)
        full_end = tl.maximum(0, offset + m0)
    else:
        k_limit = total_k
        full_end = total_k

    # Fast path: completely unmasked prefix blocks
    n_full_blocks = full_end // BLOCK_N
    for blk in range(0, n_full_blocks):
        k_idx = blk * BLOCK_N + offs_n
        kt = tl.load(
            k_base + k_idx[None, :] * sk_t + offs_d[:, None],
            mask=mask_d[:, None],
            other=0.0,
        )
        s = tl.dot(q, kt) * SCALE
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        v = tl.load(
            v_base + k_idx[:, None] * sv_t + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # Tail / causal boundary blocks
    total_blocks = tl.cdiv(k_limit, BLOCK_N)
    for blk in range(n_full_blocks, total_blocks):
        k_idx = blk * BLOCK_N + offs_n
        in_k = k_idx < total_k
        if CAUSAL:
            valid = in_k[None, :] & (k_idx[None, :] <= (offset + offs_m)[:, None])
        else:
            valid = in_k[None, :] & mask_m[:, None]
        kt = tl.load(
            k_base + k_idx[None, :] * sk_t + offs_d[:, None],
            mask=in_k[None, :] & mask_d[:, None],
            other=0.0,
        )
        s = tl.dot(q, kt) * SCALE
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)
        v = tl.load(
            v_base + k_idx[:, None] * sv_t + offs_d[None, :],
            mask=in_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    empty = l_i == 0.0
    out = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    o_base = O + b * so_b + qh * so_h
    tl.store(
        o_base + offs_m[:, None] * so_t + offs_d[None, :],
        out.to(O.dtype.element_ty),
        mask=mask_m[:, None] & mask_d[None, :],
    )


def _triton_prefill_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    softmax_scale: float | None = None,
    kv_len_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T_q, QH, D = q.shape
    _, T_k, KVH, _ = k.shape
    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_M = 32 if BLOCK_D >= 256 else 64
    BLOCK_N = 32 if BLOCK_D >= 256 else 64
    out = torch.empty_like(q)
    dummy_ptr = kv_len_ptr if kv_len_ptr is not None else q
    _br_causal_prefill_kernel[(triton.cdiv(T_q, BLOCK_M), B * QH)](
        q, k, v, out, dummy_ptr,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        T_q, T_k,
        scale,
        QH=QH, KVH=KVH, D=D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        CAUSAL=causal, HAS_KV_LEN_PTR=(kv_len_ptr is not None),
        num_warps=4, num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# Direct Paged-HND FP8 KV Prefill (avoids full-cache BF16 gather on non-SM120)
# ---------------------------------------------------------------------------

@triton.jit
def _paged_fp8_prefill_kernel(
    Q, KC, VC, O,
    sq_t, sq_h,
    skc_pg, skc_h, skc_t,
    svc_pg, svc_h, svc_t,
    so_t, so_h,
    T_q, KV_START,
    SCALE,
    QH: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m_blk = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // (QH // KVH)

    total_k = KV_START + T_q
    m0 = m_blk * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < T_q

    q = tl.load(
        Q + offs_m[:, None] * sq_t + qh * sq_h + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )

    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    k_limit = tl.minimum(total_k, KV_START + m0 + BLOCK_M)
    full_end = KV_START + m0
    n_full_blocks = full_end // BLOCK_N

    kc_h = KC + kvh * skc_h
    vc_h = VC + kvh * svc_h

    # Unmasked prefix blocks (no page split inside a block because BLOCK_N | PAGE)
    for blk in range(0, n_full_blocks):
        k_idx = blk * BLOCK_N + offs_n
        pg = k_idx // PAGE
        off = k_idx % PAGE
        kt = tl.load(
            kc_h + pg[None, :] * skc_pg + off[None, :] * skc_t + offs_d[:, None],
        ).to(tl.bfloat16)
        s = tl.dot(q, kt) * SCALE
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        v = tl.load(
            vc_h + pg[:, None] * svc_pg + off[:, None] * svc_t + offs_d[None, :],
        ).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    total_blocks = tl.cdiv(k_limit, BLOCK_N)
    for blk in range(n_full_blocks, total_blocks):
        k_idx = blk * BLOCK_N + offs_n
        in_k = k_idx < total_k
        pg = k_idx // PAGE
        off = k_idx % PAGE
        valid = in_k[None, :] & (k_idx[None, :] <= (KV_START + offs_m)[:, None])
        kt = tl.load(
            kc_h + pg[None, :] * skc_pg + off[None, :] * skc_t + offs_d[:, None],
            mask=in_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        s = tl.dot(q, kt) * SCALE
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)
        v = tl.load(
            vc_h + pg[:, None] * svc_pg + off[:, None] * svc_t + offs_d[None, :],
            mask=in_k[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    empty = l_i == 0.0
    out = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    tl.store(
        O + offs_m[:, None] * so_t + qh * so_h + offs_d[None, :],
        out.to(O.dtype.element_ty),
        mask=mask_m[:, None],
    )


def prefill_attn_fp8_paged(
    q: torch.Tensor,
    kpool: torch.Tensor,
    vpool: torch.Tensor,
    kv_start: int,
    sm_scale: float,
) -> torch.Tensor:
    """Direct causal prefill attention over HND paged FP8 KV pools.

    q: [1, T_q, QH, D] bf16
    kpool, vpool: [num_pages, KVH, PAGE, D] float8_e4m3fn
    """
    _, T_q, QH, D = q.shape
    KVH = kpool.shape[1]
    PAGE = kpool.shape[2]
    q0 = q[0].contiguous()
    out0 = torch.empty_like(q0)
    BLOCK_M = 32
    BLOCK_N = 32
    _paged_fp8_prefill_kernel[(triton.cdiv(T_q, BLOCK_M), QH)](
        q0, kpool, vpool, out0,
        q0.stride(0), q0.stride(1),
        kpool.stride(0), kpool.stride(1), kpool.stride(2),
        vpool.stride(0), vpool.stride(1), vpool.stride(2),
        out0.stride(0), out0.stride(1),
        T_q, int(kv_start),
        float(sm_scale),
        QH=QH, KVH=KVH, D=D, PAGE=PAGE,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=2,
    )
    return out0.unsqueeze(0)


# ---------------------------------------------------------------------------
# Public FlashAttention-2 compatible API
# ---------------------------------------------------------------------------

def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Drop-in replacement for flash_attn.flash_attn_func on ROCm / SDPA."""
    B, T_q, H_q, D = q.shape
    T_k = k.shape[1]
    H_kv = k.shape[2]

    if causal and 1 < T_q < T_k and q.is_cuda:
        return _triton_prefill_attn(q, k, v, causal=True, softmax_scale=softmax_scale)

    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    gqa = H_q != H_kv
    if causal and T_q > T_k:
        # Rare fallback: bottom-right alignment when T_q > T_k
        offset = T_k - T_q
        q_pos = torch.arange(T_q, device=q.device)[:, None]
        k_pos = torch.arange(T_k, device=q.device)[None, :]
        mask = k_pos <= (offset + q_pos)
        out = F.scaled_dot_product_attention(
            qt, kt, vt, attn_mask=mask, dropout_p=dropout_p,
            is_causal=False, scale=softmax_scale, enable_gqa=gqa,
        )
    else:
        out = F.scaled_dot_product_attention(
            qt, kt, vt, dropout_p=dropout_p,
            is_causal=(causal and T_q > 1 and T_q == T_k),
            scale=softmax_scale, enable_gqa=gqa,
        )
    return out.transpose(1, 2).contiguous()


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Graph-safe drop-in replacement for flash_attn.flash_attn_with_kvcache."""
    B, T_q, H_q, D = q.shape
    H_kv = k_cache.shape[2]

    if cache_seqlens is None:
        seqlens = torch.zeros(B, dtype=torch.int32, device=q.device)
    elif isinstance(cache_seqlens, int):
        seqlens = torch.full((B,), cache_seqlens, dtype=torch.int32, device=q.device)
    else:
        seqlens = cache_seqlens.to(dtype=torch.int32)
        if seqlens.ndim == 0:
            seqlens = seqlens.reshape(1)

    if k is not None and v is not None:
        kv_cache_append(k_cache, v_cache, k, v, seqlens)

    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    G = H_q // H_kv

    # Small-T decode path: split-KV kernel saturates all CUs and is graph-safe
    if B == 1 and causal and (T_q * G) <= 64 and D in (64, 128, 256):
        from sash.kernels.kernels import fused_decode_attn
        return fused_decode_attn(q, k_cache, v_cache, seqlens, H_kv, scale)

    # Larger T (e.g. MTP local prefill) or non-causal: tiled Triton prefill reading seqlens on GPU
    return _triton_prefill_attn(
        q, k_cache, v_cache, causal=causal, softmax_scale=scale, kv_len_ptr=seqlens,
    )
