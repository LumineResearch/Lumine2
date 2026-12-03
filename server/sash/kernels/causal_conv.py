"""Depthwise causal convolution for the Gated DeltaNet prefill."""
import sys

if sys.platform == "win32":
    from fla.modules.conv import causal_conv1d
    from torch.nn import functional as F

    def causal_conv1d_fn(x, weight, bias=None, *, activation=None, initial_states=None):
        """Prefix history uses the previous width-1 samples, oldest first."""
        if activation not in (None, "silu"):
            raise ValueError(f"Unsupported activation: {activation}")
        # FLA expects [B,T,C] inputs and a [B,C,W] state. Its oldest
        # state slot is unused; SASH stores only the W-1 contributing taps.
        state = None if initial_states is None else F.pad(initial_states, (1, 0))
        out, _ = causal_conv1d(x.transpose(1, 2), weight=weight, bias=bias,
                               initial_state=state, activation=activation, backend="triton")
        return out.transpose(1, 2)
else:
    from causal_conv1d import causal_conv1d_fn
