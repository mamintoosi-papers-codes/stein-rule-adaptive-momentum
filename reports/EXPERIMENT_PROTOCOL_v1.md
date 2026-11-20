# Experiment protocol v1 — SR-Adam manuscript

Status: design specification for the next reproducibility run. This file does not claim that the existing results were generated under this protocol.

## A. Comparison arms and naming

Use the following canonical names in code, metadata, figures, and manuscript:

| Canonical ID | Manuscript label | Definition |
|---|---|---|
| `sgdm` | SGD (momentum) | PyTorch SGD, momentum 0.9 |
| `adamw` | AdamW | PyTorch AdamW, AMSGrad disabled |
| `adamw_amsgrad` | AdamW (AMSGrad) | PyTorch AdamW, AMSGrad enabled |
| `sradam` | SR-Adam | The repository implementation in `code/sr_adam.py`; AMSGrad preconditioner enabled |

The code's legacy ID `amsgrad` may be accepted as an input alias during migration, but new output files must use `adamw_amsgrad`. Never label this arm simply "AMSGrad" in the manuscript.

For Adam-family comparisons, explicitly record and align `betas`, `eps`, AMSGrad setting and weight decay. Use decoupled weight decay for AdamW, AdamW (AMSGrad), and SR-Adam. Weight decay may be zero or task-specific, but must be the same search dimension and candidate budget within a comparison unless a documented task-specific reason requires otherwise. SGD's coupled L2 implementation is not identical to AdamW decoupled decay; report this distinction rather than implying exact equivalence.

The paper's current SR-Adam definition uses `var_window="beta1"`. Preserve it for the primary reproduction. Treat `var_window="matched"` as a separate estimator ablation, not a silent implementation update.

## B. Comparison protocols (keep separate)

### B1. Independently tuned performance comparison

Use for tabular, graph, controlled-noise and CNN performance tables.

- Tune each optimizer using training data and a dedicated validation set only.
- Keep the final test set sealed until all hyperparameters and checkpoints are fixed.
- Use equal tuning-seed counts and equal numbers of candidate configurations per optimizer within each task.
- Optimizer-specific LR ranges are allowed when justified by scale differences; record the exact candidates and do not call them identical grids unless the candidate values really are identical.
- Select by the same validation metric used for the task's scientific objective.
- Refit/evaluate with a predeclared final seed schedule, shared across optimizers for paired comparisons.
- Do not use final test loss/accuracy to choose LR, weight decay, beta values, early stopping, or model checkpoints.

### B2. Common-step-size controlled comparison

Use only where the scientific question is the effect of the update rule under matched hyperparameters (currently the batch-size study, and the explicit common-LR dimension-sweep ablation).

- Use identical LR, data realization, initialization, minibatch sequence and training budget for the compared optimizers.
- Keep this arm separate from B1; it is not a substitute for tuned performance comparison.
- Explain that the result measures behavior under a shared configuration, not each method's best achievable performance.

## C. Seed and random-stream policy

For each experiment family, predeclare:
- tuning seeds;
- final evaluation seeds;
- data/split seeds;
- initialization seeds;
- minibatch-order seeds;
- synthetic-noise seeds.

Use the same final seed IDs for all optimizers in a paired comparison. Where practical, use independent generators for data generation, minibatch sampling and additive noise, so that consuming extra random numbers in one code path cannot alter another stream.

Tuning seeds must be disjoint from final evaluation seeds when tuning depends on random task/data realizations. For fixed benchmark datasets, split seeds should be shared across optimizers; the split must be created once and reused.

Recommended minimums:
- Monte Carlo theory checks: preserve the replicate counts required by the theorem-validation design; these are not optimizer benchmark seeds.
- Lightweight tabular/controlled tasks: target 10 final paired seeds where computationally reasonable; if retaining 5, report uncertainty and avoid strong significance claims.
- GNN: use at least 5 paired final seeds per dataset/noise condition; tune on separate seeds or a fixed validation split.
- CNN: retain 5 only as exploratory evidence unless the compute budget permits a larger predeclared final sample. The current CIFAR-10 test partition has already been inspected, so it cannot become an untouched confirmatory holdout by rerunning.

## D. Equal budgets and metrics

Within each experiment:
- Fix architecture/model, data split, batch size, number of optimizer steps or epochs, augmentation, scheduler, evaluation cadence and stopping rule across optimizers.
- If early stopping is used, use the same validation set, evaluation cadence and patience definition; store the selected checkpoint and stopping step.
- Report the primary metric and useful secondary diagnostics. For optimization tasks, retain terminal objective/loss and, where meaningful, validation metric, time per step, steps-to-threshold and gate-open fraction.
- Do not compare a best validation checkpoint for one optimizer with the final-epoch checkpoint for another unless the same checkpoint rule applies to all.

## E. Task-family protocol

| Family | Primary protocol | Validation / selection | Final evaluation |
|---|---|---|---|
| Monte Carlo risk studies A–D | Fixed theoretical design; no optimizer tuning | Not applicable | Fixed distributions, dimensions, constants and replicate counts; preserve independent Monte Carlo seed streams |
| Controlled-noise quadratic/logistic | B1 for tuned comparison | Exact known objective for quadratic where it is part of the design; clean synthetic validation set for logistic | Paired final seeds and fixed steps; report each noise level |
| Batch-size synthetic network | B2 mechanism study | No tuning; shared LR by design | Same teacher, initialization and minibatch streams; save per-seed metrics and noise diagnostics |
| Dimension sweep | B1 primary; B2 common-LR ablation | Validation or analytically defined objective; no final test leakage | Same dimensions/noise settings/seeds across optimizer arms |
| Tabular regression/classification | B1 | Carve validation from training split; never use the test partition for tuning | Fixed paired splits and final seeds; test metrics computed once after selection |
| GNN node classification | B1 | Official validation mask; clean-label validation selection | Fixed graph splits/masks, paired initialization/noise seeds, final test mask only |
| CIFAR-10 ResNet-18 | B1 exploratory benchmark | Fixed stratified validation split and common LR × WD candidate grid | Five paired refits may be retained as exploratory; disclose prior test-set inspection |

## F. Required run manifest and raw records

Every experiment run must write:
- experiment ID and protocol version;
- canonical optimizer ID and complete optimizer parameters;
- dataset/task identifier, data source/version and split hash;
- all tuning candidates, tuning seeds, per-candidate validation scores and selected configuration;
- final seed IDs and per-seed primary/secondary metrics;
- step/epoch count, batch size, scheduler, early-stopping rule and checkpoint selection;
- software versions (Python, PyTorch, NumPy, CUDA, relevant libraries), device information;
- git commit SHA, command line, timestamp and output paths.

Store per-seed observations, not only means and standard deviations. Derived summaries, confidence intervals, paired tests and figures should be generated from these records.

Use strict JSON (no NaN/Infinity). Represent unavailable metrics as `null` and include an explicit status/reason for failed or skipped runs.

## G. Statistical reporting

- For paired comparisons, calculate differences within seed and report mean paired difference, standard deviation or confidence interval, and the number of paired observations.
- Use paired tests only when their assumptions and sample size are defensible. With small seed counts, emphasize effect sizes and uncertainty rather than binary significance.
- If multiple settings are used to make a global claim, report the denominator and define the win/tie/loss rule in advance. Apply a multiple-comparison correction when making a family of inferential claims.
- Do not select only favourable settings for the abstract or aggregate figure. Preserve all planned settings, including failures and ties.

## H. Execution gates

1. Optimizer unit tests pass, including equivalence of SR-Adam's gate-closed update to AdamW (AMSGrad) within numerical tolerance.
2. Validation/test separation tests pass for every tuning driver.
3. Smoke runs create complete manifests and per-seed records.
4. Re-running a smoke run with the same environment/configuration reproduces results within the declared deterministic tolerance.
5. The artifact validator confirms every manuscript table/figure maps to a fresh source artifact and checks all numerical cells.
6. Only then start full compute runs.

## I. Known caveats to carry forward

- CIFAR-10 test data has been inspected in earlier project runs; its results remain exploratory.
- The batch-size experiment is a shared-step-size mechanism study, not an independently tuned optimizer contest.
- The common-LR dimension sweep is an explicit ablation, not the primary performance comparison.
- The `matched` variance-window option changes the SR-Adam estimator and must be reported as an ablation if tested.
- Theoretical Monte Carlo replicate counts and optimizer benchmark seed counts serve different purposes and must not be forced into one common number.
