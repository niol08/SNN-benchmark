"""
PyTorch implementation of the shared LIF network defined in lif_spec.py, with a
surrogate-gradient spike function so it can be trained by back-propagation.

The forward pass is arithmetically identical to lif_spec.forward_reference; the
only addition is the surrogate derivative used on the backward pass (the hard
threshold has zero gradient almost everywhere). After training we export W1, W2
and hand them to the numpy reference / Brian2 / Nengo, which all replay the very
same dynamics.

Run under the MAIN venv (needs torch).
"""
import torch
import torch.nn as nn

from lif_spec import (
    N_CH, N_HIDDEN, N_CLASSES, THRESHOLD, beta_hidden, beta_out,
)


class SurrGradSpike(torch.autograd.Function):
    """Heaviside in forward, fast-sigmoid surrogate in backward (Zenke & Vogels)."""
    scale = 10.0

    @staticmethod
    def forward(ctx, x):            # x = U - threshold
        ctx.save_for_backward(x)
        return (x >= 0).float()     # matches numpy reference `U >= THRESHOLD`

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        sg = 1.0 / (SurrGradSpike.scale * torch.abs(x) + 1.0) ** 2
        return grad_output * sg


spike_fn = SurrGradSpike.apply


class LIFNet(nn.Module):
    def __init__(self, w1_std=0.2, w2_std=0.05, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W1 = nn.Parameter(torch.randn(N_CH, N_HIDDEN, generator=g) * w1_std)
        self.W2 = nn.Parameter(torch.randn(N_HIDDEN, N_CLASSES, generator=g) * w2_std)
        self.beta_h = beta_hidden()
        self.beta_o = beta_out()

    def forward(self, x, return_spikes=False):
        """x: (B, T, C) float in {0,1}. Returns logits (B, K) [, spikes (B,T,H)]."""
        B, T_, _ = x.shape
        U = x.new_zeros(B, N_HIDDEN)
        Vout = x.new_zeros(B, N_CLASSES)
        out_max = x.new_full((B, N_CLASSES), -1e9)
        spike_total = x.new_zeros(())          # scalar: total hidden spikes (for reg)
        rec = [] if return_spikes else None

        for t in range(T_):
            U = self.beta_h * U + x[:, t, :] @ self.W1
            S = spike_fn(U - THRESHOLD)
            U = U * (1.0 - S)                   # reset-to-zero
            Vout = self.beta_o * Vout + S @ self.W2
            out_max = torch.maximum(out_max, Vout)
            spike_total = spike_total + S.sum()
            if return_spikes:
                rec.append(S.detach())

        if return_spikes:
            return out_max, torch.stack(rec, dim=1)
        return out_max, spike_total / B          # mean total hidden spikes / sample
