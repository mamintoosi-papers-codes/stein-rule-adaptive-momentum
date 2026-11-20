"""Shared optimizer construction for the SR-Adam manuscript experiments.

Canonical optimizer IDs:
  sgdm, adamw, adamw_amsgrad, sradam

The legacy ID "amsgrad" remains accepted as an alias for adamw_amsgrad.
Experiment drivers should pass task-specific weight decay and SR-Adam options
explicitly; this module intentionally does not impose one global LR or WD.
"""
from __future__ import annotations

import torch

from sr_adam import SRAdam

ALIASES = {"amsgrad": "adamw_amsgrad"}
LABELS = {
    "sgdm": "SGD with momentum",
    "adamw": "AdamW",
    "adamw_amsgrad": "AdamW (AMSGrad)",
    "sradam": "SR-Adam",
}


def canonical_optimizer_id(name: str) -> str:
    key = str(name).lower()
    return ALIASES.get(key, key)


def build_optimizer(
    name,
    params,
    lr,
    *,
    weight_decay=0.0,
    betas=(0.9, 0.999),
    eps=1e-8,
    momentum=0.9,
    amsgrad=True,
    warmup=5,
    track_stats=False,
    **sradam_options,
):
    """Construct one of the shared paper optimizers.

    Weight decay is forwarded as coupled L2 for SGD and decoupled AdamW-style
    decay for AdamW, AdamW (AMSGrad), and SR-Adam.
    """
    key = canonical_optimizer_id(name)
    if key == "sgdm":
        return torch.optim.SGD(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    if key == "adamw":
        return torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, amsgrad=False
        )
    if key == "adamw_amsgrad":
        return torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, amsgrad=True
        )
    if key == "sradam":
        options = dict(sradam_options)
        options.setdefault("amsgrad", amsgrad)
        options.setdefault("warmup", warmup)
        options.setdefault("track_stats", track_stats)
        return SRAdam(
            params, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, **options
        )
    raise ValueError(f"Unknown optimizer: {name!r}")
