"""Deterministic smoke tests for adaptive-memory optimizers."""
import torch
from adaptive_memory import AMAdamW, AMMomentum


def test_am_momentum_finite_and_bounded():
    torch.manual_seed(11)
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    opt = AMMomentum([p], lr=0.01, beta_max=0.89, lam=0.1)
    for _ in range(20):
        p.grad = torch.randn_like(p)
        opt.step()
        assert torch.isfinite(p).all()
        assert 0.0 <= opt.state[p]["beta"] <= 0.89


def test_am_adamw_finite_and_bounded():
    torch.manual_seed(12)
    p = torch.nn.Parameter(torch.randn(17, dtype=torch.float64))
    opt = AMAdamW([p], lr=1e-3, weight_decay=0.01)
    for _ in range(30):
        p.grad = torch.randn_like(p)
        opt.step()
        assert torch.isfinite(p).all()
        assert 0.0 <= opt.state[p]["beta"] <= 0.89


def test_first_step_matches_adaptive_memory_initialization():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0], dtype=torch.float64))
    opt = AMAdamW([p], lr=0.01, weight_decay=0.0, lam=0.0, beta_max=0.89)
    g = torch.tensor([0.5, -0.25], dtype=torch.float64)
    p.grad = g.clone()
    opt.step()
    # With d_0=0, the first-step formula clips beta to beta_max.
    assert abs(opt.state[p]["beta"] - 0.89) < 1e-12
    assert torch.allclose(opt.state[p]["direction"], (1.0 - 0.89) * g)


if __name__ == "__main__":
    test_am_momentum_finite_and_bounded()
    test_am_adamw_finite_and_bounded()
    test_first_step_matches_adaptive_memory_initialization()
    print("All adaptive-memory smoke tests passed.")
