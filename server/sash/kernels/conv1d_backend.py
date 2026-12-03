"""Causal depthwise 1D convolution backend with pure-PyTorch fallback for AMD ROCm.

Uses `causal_conv1d.causal_conv1d_fn` when the native CUDA extension is installed,
and falls back to an exact `torch.nn.functional.conv1d` implementation otherwise.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from causal_conv1d import causal_conv1d_fn as _native_causal_conv1d_fn
    HAS_NATIVE_CAUSAL_CONV1D = True
except ImportError:
    _native_causal_conv1d_fn = None
    HAS_NATIVE_CAUSAL_CONV1D = False


def _torch_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = None,
):
    """Exact depthwise causal conv1d matching causal_conv1d.causal_conv1d_fn.

    Args:
        x: [B, D, L]
        weight: [D, W]
        bias: optional [D]
        initial_states: optional [B, D, W - 1]
        activation: None, 'silu', or 'swish'
    """
    if seq_idx is not None:
        raise NotImplementedError("seq_idx is not supported in the PyTorch causal_conv1d fallback")
    if x.ndim != 3:
        raise ValueError(f"Expected 3D input [B, D, L], got {tuple(x.shape)}")
    _, D, L = x.shape
    W = weight.shape[-1]
    keep = W - 1

    if initial_states is not None:
        x_pad = torch.cat([initial_states.to(dtype=x.dtype, device=x.device), x], dim=-1)
    elif keep > 0:
        x_pad = F.pad(x, (keep, 0))
    else:
        x_pad = x

    out = F.conv1d(
        x_pad,
        weight.to(dtype=x.dtype, device=x.device).unsqueeze(1),
        bias=None if bias is None else bias.to(dtype=x.dtype, device=x.device),
        groups=D,
    )
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation={activation!r}; expected None, 'silu', or 'swish'")

    if return_final_states:
        final_states = x_pad[:, :, -keep:].contiguous() if keep > 0 else x.new_empty(x.shape[0], D, 0)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
            final_states = final_states_out
        return out, final_states
    return out


causal_conv1d_fn = _native_causal_conv1d_fn if HAS_NATIVE_CAUSAL_CONV1D else _torch_causal_conv1d_fn
