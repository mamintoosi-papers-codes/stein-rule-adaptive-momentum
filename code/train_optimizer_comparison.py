"""
Validation-tuned CIFAR comparison for AdamW-family and related optimizers.

Protocol:
1. Make one deterministic, class-stratified validation split from CIFAR training data.
2. Tune every optimizer over the same learning-rate x weight-decay grid and
   the same tuning seeds, using validation accuracy only.
3. Refit each optimizer on the complete CIFAR training set with its selected
   hyperparameters.
4. Evaluate the CIFAR test set once per final seed, after training is complete.

The harness is an empirical comparison utility, not an exact reproduction of
any external optimizer paper.
"""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from adaptive_memory import AMAdamW, AMMomentum
from sr_adam import SRAdam
from optimizer_factory import build_optimizer
from lion import Lion


# Trial-level GPU cooldown. The runner sets the pause duration; no training
# run is interrupted between epochs.
_GPU_COOLDOWN_SECONDS = float(os.environ.get("GPU_COOLDOWN_SECONDS", "180"))
_TRIALS_COMPLETED = 0
_TOTAL_TRIALS = None


def cool_down_between_trials(device):
    """Pause after a completed training trial, before starting the next one."""
    global _TRIALS_COMPLETED
    _TRIALS_COMPLETED += 1
    if device.type != "cuda" or _GPU_COOLDOWN_SECONDS <= 0:
        return
    if _TOTAL_TRIALS is not None and _TRIALS_COMPLETED >= _TOTAL_TRIALS:
        return
    torch.cuda.synchronize(device)
    print(
        f"GPU cooldown: trial {_TRIALS_COMPLETED}/{_TOTAL_TRIALS}; "
        f"sleeping {_GPU_COOLDOWN_SECONDS / 60:.1f} minutes before next trial",
        flush=True,
    )
    time.sleep(_GPU_COOLDOWN_SECONDS)
    print("GPU cooldown complete.", flush=True)


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(architecture, n_classes):
    """Build the requested image classifier."""
    if architecture == "smallcnn":
        return SmallCNN(n_classes)
    if architecture == "resnet18_cifar":
        # CIFAR images are 32x32: use a 3x3 stem and remove ImageNet max-pooling.
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model
    raise ValueError(f"Unknown architecture: {architecture}")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(name, noise):
    if name == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    else:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)

    class AddNoise:
        def __call__(self, x):
            return x if noise <= 0 else x + noise * torch.randn_like(x)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        AddNoise(),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def stratified_split(targets, val_fraction, seed):
    """Return deterministic class-stratified train/validation indices."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train_indices, val_indices = [], []
    for label in np.unique(targets):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_fraction)))
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def make_datasets(name, root, noise, val_fraction, split_seed):
    train_tf, eval_tf = get_transforms(name, noise)
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    train_aug = cls(root=root, train=True, download=True, transform=train_tf)
    train_eval = cls(root=root, train=True, download=True, transform=eval_tf)
    test_set = cls(root=root, train=False, download=True, transform=eval_tf)

    train_indices, val_indices = stratified_split(
        train_aug.targets, val_fraction, split_seed)
    return (
        Subset(train_aug, train_indices),
        Subset(train_eval, val_indices),
        train_aug,
        test_set,
    )


def make_loader(dataset, batch_size, workers, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        generator=generator,
        persistent_workers=workers > 0,
    )


def build_optimizer_for_experiment(name, model, args, lr, weight_decay):
    if name in ("adamw", "amsgrad", "sradam"):
        return build_optimizer(
            name, model.parameters(), lr,
            betas=(args.beta1, args.beta2), weight_decay=weight_decay,
            amsgrad=True,
        )
    if name == "am_adamw":
        return AMAdamW(
            model.parameters(), lr=lr, betas=(args.beta1, args.beta2),
            weight_decay=weight_decay, beta_max=args.beta_max, lam=args.lam)
    if name == "am_mgd":
        return AMMomentum(
            model.parameters(), lr=lr, beta_max=args.beta_max, lam=args.lam)
    if name == "lion":
        return Lion(
            model.parameters(), lr=lr,
            betas=(args.lion_beta1, args.lion_beta2),
            weight_decay=weight_decay)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += y.numel()
    return correct / n, loss_sum / n


def train_epochs(model, optimizer, loader, epochs, device, scheduler_name="none"):
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                if scheduler_name == "cosine" else None)
    model.train()
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()


def append_row(writer, file_handle, **kwargs):
    writer.writerow(kwargs)
    file_handle.flush()
    os.fsync(file_handle.fileno())


def trial_key(row):
    return (
        row.get("phase"), row.get("dataset"), row.get("optimizer"),
        str(row.get("seed")), str(row.get("lr")), str(row.get("weight_decay")),
    )


def load_completed_rows(path):
    rows = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    return rows


def tune_one(args, ds, opt_name, lr, weight_decay, seed, train_set,
             val_set, writer, file_handle, completed):
    key = ("tune", ds, opt_name, str(seed), str(lr), str(weight_decay))
    if key in completed:
        row = completed[key]
        return float(row["validation_accuracy"]), float(row["validation_loss"])

    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = 10 if ds == "cifar10" else 100
    train_loader = make_loader(
        train_set, args.batch_size, args.workers, True, seed + 1000)
    val_loader = make_loader(
        val_set, args.eval_batch_size, args.workers, False, seed + 2000)
    model = build_model(args.architecture, n_classes).to(device)
    optimizer = build_optimizer_for_experiment(opt_name, model, args, lr, weight_decay)
    start = time.time()
    train_epochs(model, optimizer, train_loader, args.tune_epochs, device, args.scheduler)
    val_acc, val_loss = evaluate(model, val_loader, device)
    elapsed = time.time() - start
    row = dict(
        phase="tune", dataset=ds, optimizer=opt_name, seed=seed,
        epochs=args.tune_epochs, lr=lr, weight_decay=weight_decay,
        validation_accuracy=val_acc, validation_loss=val_loss,
        test_accuracy="", test_loss="", seconds=elapsed,
    )
    append_row(writer, file_handle, **row)
    completed[key] = row
    print(
        f"TUNE {args.architecture:14s} {ds:8s} {opt_name:9s} seed={seed} lr={lr:g} "
        f"wd={weight_decay:g} val_acc={val_acc:.4f}",
        flush=True,
    )
    cool_down_between_trials(device)
    return val_acc, val_loss


def select_hyperparameters(args, ds, opt_name, train_set, val_set, writer,
                           file_handle, completed):
    # AM-MGD has no weight-decay parameter in the source algorithm. Do not
    # create duplicate trials that appear to tune a parameter it ignores.
    if opt_name == "am_mgd":
        candidates = [(lr, 0.0) for lr in args.lr_grid]
    else:
        candidates = list(itertools.product(args.lr_grid, args.weight_decay_grid))
    scores = []
    for lr, wd in candidates:
        seed_scores = [
            tune_one(args, ds, opt_name, lr, wd, seed, train_set,
                     val_set, writer, file_handle, completed)
            for seed in args.tune_seed_list
        ]
        mean_acc = float(np.mean([x[0] for x in seed_scores]))
        mean_loss = float(np.mean([x[1] for x in seed_scores]))
        scores.append((mean_acc, -mean_loss, lr, wd, mean_loss))
    # Validation accuracy is primary; validation loss breaks exact ties.
    best = max(scores, key=lambda x: (x[0], x[1]))
    return {
        "lr": best[2],
        "weight_decay": best[3],
        "mean_validation_accuracy": best[0],
        "mean_validation_loss": best[4],
        "tuning_seeds": args.tune_seed_list,
        "grid_size": len(candidates),
        "weight_decay_tuned": opt_name != "am_mgd",
        "note": ("AM-MGD has no weight-decay parameter; weight_decay is fixed at 0."
                 if opt_name == "am_mgd" else None),
    }


def final_one(args, ds, opt_name, seed, lr, weight_decay, full_train_set,
              test_set, writer, file_handle, completed):
    key = ("final", ds, opt_name, str(seed), str(lr), str(weight_decay))
    if key in completed:
        print(f"SKIP completed FINAL {ds} {opt_name} seed={seed}", flush=True)
        return

    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = 10 if ds == "cifar10" else 100
    train_loader = make_loader(
        full_train_set, args.batch_size, args.workers, True, seed + 3000)
    test_loader = make_loader(
        test_set, args.eval_batch_size, args.workers, False, seed + 4000)
    model = build_model(args.architecture, n_classes).to(device)
    optimizer = build_optimizer_for_experiment(opt_name, model, args, lr, weight_decay)
    start = time.time()
    train_epochs(model, optimizer, train_loader, args.epochs, device, args.scheduler)

    # The test set is touched only here, once after final training.
    test_acc, test_loss = evaluate(model, test_loader, device)
    elapsed = time.time() - start
    row = dict(
        phase="final", dataset=ds, optimizer=opt_name, seed=seed,
        epochs=args.epochs, lr=lr, weight_decay=weight_decay,
        validation_accuracy="", validation_loss="",
        test_accuracy=test_acc, test_loss=test_loss, seconds=elapsed,
    )
    append_row(writer, file_handle, **row)
    completed[key] = row
    print(
        f"FINAL {args.architecture:14s} {ds:8s} {opt_name:9s} seed={seed} "
        f"test_acc={test_acc:.4f} test_loss={test_loss:.4f}",
        flush=True,
    )
    cool_down_between_trials(device)


def main():
    ap = argparse.ArgumentParser(
        description="Equal-budget validation tuning and held-out CIFAR testing.")
    ap.add_argument("--architecture", choices=["smallcnn", "resnet18_cifar"],
                    default="smallcnn",
                    help="Classifier architecture; resnet18_cifar uses a CIFAR-sized stem.")
    ap.add_argument("--datasets", nargs="+", default=["cifar10"],
                    choices=["cifar10", "cifar100"])
    ap.add_argument("--optimizers", nargs="+",
                    default=["adamw", "amsgrad", "sradam", "am_adamw", "lion"],
                    choices=["adamw", "amsgrad", "sradam", "am_adamw", "am_mgd", "lion"])
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="none",
                    help="Learning-rate schedule; use cosine for the CIFAR ResNet18 runs.")
    ap.add_argument("--epochs", type=int, default=100,
                    help="Final refit epochs after hyperparameter selection.")
    ap.add_argument("--tune-epochs", type=int, default=20)
    ap.add_argument("--tune-seeds", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5,
                    help="Number of independent final refit/test seeds.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=20261108)
    ap.add_argument("--lr-grid", nargs="+", type=float,
                    default=[1e-4, 3e-4, 1e-3, 3e-3])
    ap.add_argument("--weight-decay-grid", nargs="+", type=float,
                    default=[0.0, 1e-4, 1e-2])
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--lion-beta1", type=float, default=0.9)
    ap.add_argument("--lion-beta2", type=float, default=0.99)
    ap.add_argument("--beta-max", type=float, default=0.89)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="Resume from an existing CSV; completed trials are skipped.")
    args = ap.parse_args()

    if args.epochs < 1 or args.tune_epochs < 1 or args.tune_seeds < 1 or args.seeds < 1:
        ap.error("epochs, tune-epochs, tune-seeds, and seeds must be positive")
    if not 0.0 < args.val_fraction < 1.0:
        ap.error("val-fraction must be strictly between 0 and 1")
    if not args.lr_grid or any(x <= 0 for x in args.lr_grid):
        ap.error("all learning rates must be positive")
    if not args.weight_decay_grid or any(x < 0 for x in args.weight_decay_grid):
        ap.error("weight decays must be nonnegative")

    repo_root = Path(__file__).resolve().parents[1]
    args.data_root = str(
        Path(args.data_root).expanduser().resolve()
        if args.data_root else repo_root / "data")
    args.tune_seed_list = list(range(args.tune_seeds))

    os.makedirs("results", exist_ok=True)
    if args.resume and not args.out:
        ap.error("--resume requires --out pointing to the existing CSV")
    out = args.out or os.path.join(
        "results", f"validation_comparison_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    existing_rows = load_completed_rows(out) if args.resume else []
    completed = {trial_key(row): row for row in existing_rows}

    global _TRIALS_COMPLETED, _TOTAL_TRIALS
    _TRIALS_COMPLETED = len(completed)
    tuning_trials = sum(
        len(args.lr_grid) * (1 if opt == "am_mgd" else len(args.weight_decay_grid))
        * args.tune_seeds
        for opt in args.optimizers
    )
    _TOTAL_TRIALS = len(args.datasets) * (
        tuning_trials + len(args.optimizers) * args.seeds
    )
    if args.resume and not os.path.exists(out):
        ap.error(f"Cannot resume: CSV does not exist: {out}")

    fields = [
        "phase", "dataset", "optimizer", "seed", "epochs", "lr",
        "weight_decay", "validation_accuracy", "validation_loss",
        "test_accuracy", "test_loss", "seconds",
    ]
    selected = {}
    file_mode = "a" if args.resume and os.path.getsize(out) > 0 else "w"
    with open(out, file_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if file_mode == "w":
            writer.writeheader()
            f.flush()
            os.fsync(f.fileno())
        for ds in args.datasets:
            train_set, val_set, full_train_set, test_set = make_datasets(
                ds, args.data_root, args.noise, args.val_fraction, args.split_seed)
            selected[ds] = {}
            for opt_name in args.optimizers:
                choice = select_hyperparameters(
                    args, ds, opt_name, train_set, val_set, writer,
                    f, completed)
                selected[ds][opt_name] = choice
                print(f"SELECTED {ds} {opt_name}: {choice}", flush=True)

            for opt_name in args.optimizers:
                choice = selected[ds][opt_name]
                for seed in range(args.seeds):
                    final_one(
                        args, ds, opt_name, seed, choice["lr"],
                        choice["weight_decay"], full_train_set, test_set,
                        writer, f, completed)

    meta = vars(args).copy()
    meta.update(
        output=os.path.abspath(out),
        resume=args.resume,
        completed_trials=len(completed),
        selected_hyperparameters=selected,
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        test_protocol="one held-out test evaluation after each final refit",
        validation_protocol="fixed class-stratified split; equal grid and tuning seeds per optimizer",
    )
    with open(out[:-4] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Results: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
