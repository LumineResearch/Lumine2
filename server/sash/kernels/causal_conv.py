"""Depthwise causal convolution for the Gated DeltaNet prefill."""
import sys

if sys.platform == "win32":
    import torch
    from torch.nn import functional as F

    def causal_conv1d_fn(x, weight, bias=None, *, activation=None, initial_states=None):
        """Prefix history uses the previous width-1 samples, oldest first."""
        if activation not in (None, "silu"):
            raise ValueError(f"Unsupported activation: {activation}")
        channels, width = weight.shape
        inputs = (F.pad(x, (width - 1, 0)) if initial_states is None
                  else torch.cat((initial_states, x), dim=-1))
        out = F.conv1d(inputs.float(), weight.float().unsqueeze(1),
                       bias.float() if bias is not None else None, groups=channels)
        if activation == "silu":
            out = F.silu(out)
        return out.to(x.dtype)
else:
    from causal_conv1d import causal_conv1d_fn
