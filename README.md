# Stein-Rule Shrinkage for Adaptive Momentum

This repository contains the reference implementation, reproducible experiments, and manuscript for **Stein-Rule Shrinkage for Adaptive Momentum in Stochastic Gradient Optimization (SR-Adam)**.

The repository is being initialized from the previous `risk-optimal-momentum` project. The migration keeps source code, experiment drivers, manuscript sources, and documentation separate from local datasets and run outputs.

## Repository layout

- `code/` — SR-Adam implementation, experiment drivers, analysis, and tests.
- `scripts/` — reproducible run entry points.
- `els-paper/` — Elsevier manuscript source and build files.
- `reports/` — experiment protocol, reproducibility audits, and manuscript checks.
- `data/` — local datasets and caches; contents are not tracked by Git.
- `out/` — machine-readable experiment outputs.
- `figs/` — generated figures.
- `run_logs/` — per-run logs and manifests; generated locally.

## Status

The source migration is in progress. Do not copy result archives from the old repository into this repository. After pulling the completed structure, copy only the required local dataset directory into `data/`.
