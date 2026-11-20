"""Lion (Evolved Sign Momentum) optimizer.

Reference:
X. Chen et al., "Symbolic Discovery of Optimization Algorithms",
NeurIPS 2023. The update uses a signed interpolation of the current
gradient and the previous momentum, then updates the momentum with a
second EMA coefficient. Weight decay is decoupled (AdamW-style).
"""
from __future__ import annotations
from typing import Iterable
import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    """Memory-efficient sign-momentum optimizer (commonly betas=(0.9, 0.99))."""
    def __init__(self, params: Iterable, lr: float = 3e-4,
                 betas: tuple[float, float] = (0.9, 0.99),
                 weight_decay: float = 0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
            raise ValueError("betas must contain two values in [0, 1)")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("Lion does not support sparse gradients")
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                update = m.mul(beta1).add(g, alpha=1.0 - beta1).sign()
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
                m.mul_(beta2).add_(g, alpha=1.0 - beta2)
        return loss
