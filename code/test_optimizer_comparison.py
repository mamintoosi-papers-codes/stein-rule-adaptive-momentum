"""Tests for the validation split used by the CIFAR comparison harness."""
import numpy as np

from train_optimizer_comparison import build_model, stratified_split


def test_stratified_split_is_deterministic_and_disjoint():
    targets = np.repeat(np.arange(4), 100)
    train_a, val_a = stratified_split(targets, val_fraction=0.2, seed=17)
    train_b, val_b = stratified_split(targets, val_fraction=0.2, seed=17)

    assert train_a == train_b
    assert val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a) | set(val_a) == set(range(len(targets)))


def test_stratified_split_preserves_class_proportions():
    targets = np.repeat(np.arange(10), 5000)
    train_indices, val_indices = stratified_split(
        targets, val_fraction=0.1, seed=20261108)
    train_labels = targets[train_indices]
    val_labels = targets[val_indices]

    assert len(val_indices) == 5000
    assert len(train_indices) == 45000
    assert np.all(np.bincount(val_labels, minlength=10) == 500)
    assert np.all(np.bincount(train_labels, minlength=10) == 4500)


def test_resnet18_cifar_output_shape():
    import torch

    model = build_model("resnet18_cifar", n_classes=10)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, 32, 32))
    assert tuple(output.shape) == (2, 10)


if __name__ == "__main__":
    test_resnet18_cifar_output_shape()
    test_stratified_split_is_deterministic_and_disjoint()
    test_stratified_split_preserves_class_proportions()
    print("All validation-split tests passed.")
