"""
Adaptive Memory optimizers from Topollai & Choromanska (AISTATS 2026).

AMMomentum implements the paper's AM-MGD update (Algorithm 1), used in its
CIFAR experiments. AMAdamW implements the preconditioned adaptive-memory
AdamW update (Algorithm 3 and Supplement D.1-D.2).

The stochastic AM-AdamW implementation uses the paper's first-order
approximation for the loss difference and P_{t-1}^{-1} ~= P_t^{-1}.
Adaptive beta is computed per parameter tensor (layer/block granularity).

Reference:
K. Topollai and A. E. Choromanska, "Adaptive Memory Momentum via a Model-Based
Framework for Deep Learning Optimization", AISTATS 2026, PMLR 300.
"""
from __future__ import annotations
from typing import Iterable
import torch
from torch.optim import Optimizer


class AMMomentum(Optimizer):
    """Adaptive-memory heavy-ball / MGD optimizer (paper Algorithm 1)."""

    def __init__(self, params: Iterable, lr=1e-2, beta_max=0.89, lam=0.1):
        if lr <= 0 or not 0 <= beta_max < 1 or lam < 0:
            raise ValueError("Require lr>0, beta_max in [0,1), and lam>=0.")
        super().__init__(params, dict(lr=lr, beta_max=beta_max, lam=lam))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, bmax, lam = group["lr"], group["beta_max"], group["lam"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("AMMomentum does not support sparse gradients.")
                st = self.state[p]
                if "direction" not in st:
                    st["direction"] = g.detach().clone()
                    p.add_(st["direction"], alpha=-lr)
                    st["beta"] = 0.0
                    continue
                d = st["direction"]
                diff = d - g
                denom = diff.square().sum()
                if denom.item() <= 1e-30:
                    beta = torch.as_tensor(bmax, device=p.device, dtype=p.dtype)
                else:
                    gd = (g * d).sum()
                    cross = (diff * (g + lam * d)).sum()
                    beta = (((lam + 1.0) * gd - cross) / denom).clamp(0.0, bmax)
                d_next = ((beta + lam) * d + (1.0 - beta) * g) / (1.0 + lam)
                st["direction"] = d_next
                st["beta"] = float(beta)
                p.add_(d_next, alpha=-lr)
        return loss


class AMAdamW(Optimizer):
    """
    Adaptive Memory AdamW, based on Algorithm 3 and Supplement D.1-D.2.

    beta is shared within each parameter tensor, following the paper's
    per-layer variant. The bias-correction approximation is
    1 - beta_max * product(previous adaptive betas). The first step evaluates
    the adaptive-beta formula from the zero initial direction.
    """

    def __init__(self, params: Iterable, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=1e-2, beta_max=0.89, lam=0.1):
        b1, b2 = betas
        if lr <= 0 or not (0 <= b1 < 1 and 0 <= b2 < 1):
            raise ValueError("Require lr>0 and betas in [0,1).")
        if eps <= 0 or weight_decay < 0 or not (0 <= beta_max < 1) or lam < 0:
            raise ValueError("Invalid eps, weight_decay, beta_max, or lam.")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        beta_max=beta_max, lam=lam)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta2 = group["betas"][1]
            eps = group["eps"]
            wd = group["weight_decay"]
            beta_max = group["beta_max"]
            lam = group["lam"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("AMAdamW does not support sparse gradients.")
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    st["direction"] = torch.zeros_like(p)
                    st["beta_product"] = 1.0
                st["step"] += 1
                t = st["step"]
                v = st["exp_avg_sq"]
                d = st["direction"]
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                vhat = v / (1.0 - beta2 ** t)

                # Supplement D.1 approximation to first-moment bias correction.
                p_bias = 1.0 - beta_max * st["beta_product"]
                P = (p_bias * (eps + vhat.sqrt())).clamp_min(eps)
                one_plus_lamP = 1.0 + lam * P
                P_tilde = P * one_plus_lamP

                diff = d - g
                denom = (diff.square() / P_tilde).sum()
                if denom.item() <= 1e-30:
                    beta = torch.as_tensor(beta_max, device=p.device, dtype=p.dtype)
                else:
                    # Stochastic first-order approximation from Supplement D.2:
                    # Delta f / eta ~= g^T (P^{-1} d + mu*x).
                    approx_gap_over_lr = (g * (d / P + wd * p)).sum()
                    metric_cross = (diff * (g + lam * P * d) / P_tilde).sum()
                    metric_decay = (wd * p * diff / one_plus_lamP).sum()
                    numerator = ((1.0 + wd * lr) * approx_gap_over_lr
                                 - metric_cross - metric_decay)
                    beta = (numerator / denom).clamp(0.0, beta_max)

                d_next = ((1.0 - beta) * g + (lam * P + beta) * d) / one_plus_lamP
                st["direction"] = d_next
                st["beta_product"] *= float(beta)

                # Decoupled weight decay, as in Algorithm 3.
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(d_next, P, value=-lr)
                st["beta"] = float(beta)
        return loss
