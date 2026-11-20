"""Smoke tests for the shared optimizer factory."""
import torch

from optimizer_factory import build_optimizer, canonical_optimizer_id


def _parameter():
    return torch.nn.Parameter(torch.tensor([1.0, -1.0, 0.5]))


def test_canonical_alias():
    assert canonical_optimizer_id("amsgrad") == "adamw_amsgrad"
    assert canonical_optimizer_id("AdamW") == "adamw"


def test_adamw_variants():
    p1, p2 = _parameter(), _parameter()
    adam = build_optimizer("adamw", [p1], 1e-3, weight_decay=0.01)
    ams = build_optimizer("adamw_amsgrad", [p2], 1e-3, weight_decay=0.01)
    assert isinstance(adam, torch.optim.AdamW)
    assert isinstance(ams, torch.optim.AdamW)
    assert adam.param_groups[0]["amsgrad"] is False
    assert ams.param_groups[0]["amsgrad"] is True
    assert adam.param_groups[0]["weight_decay"] == 0.01
    assert ams.param_groups[0]["weight_decay"] == 0.01


def test_sradam_defaults_and_tracking():
    p = _parameter()
    opt = build_optimizer("sradam", [p], 1e-3, track_stats=True)
    assert opt.param_groups[0]["amsgrad"] is True
    assert opt.param_groups[0]["weight_decay"] == 0.0
    assert opt.param_groups[0]["var_window"] == "beta1"
    assert opt.track_stats is True


def test_sgdm():
    p = _parameter()
    opt = build_optimizer("sgdm", [p], 0.1, momentum=0.9)
    assert isinstance(opt, torch.optim.SGD)
    assert opt.param_groups[0]["momentum"] == 0.9


if __name__ == "__main__":
    test_canonical_alias()
    test_adamw_variants()
    test_sradam_defaults_and_tracking()
    test_sgdm()
    print("optimizer_factory tests passed")
