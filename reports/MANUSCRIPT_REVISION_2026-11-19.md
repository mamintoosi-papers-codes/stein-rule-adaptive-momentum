# Manuscript revision — 2026-11-19

Branch: `revision/optimizer-labels-20261119`

This revision applies the selective reproduction findings to the Elsevier manuscript while making the optimizer identities explicit. It does not alter the mathematical method or optimizer implementation.

## Canonical optimizer names

| Name in manuscript | Implementation meaning |
|---|---|
| SGD with momentum | PyTorch SGD with momentum |
| AdamW | PyTorch AdamW with `amsgrad=False`; decoupled weight decay |
| AdamW (AMSGrad) | PyTorch AdamW with `amsgrad=True`; decoupled weight decay and running maximum of the bias-corrected second moment |
| SR-Adam | Proposed Stein-rule first-moment shrinkage method; decoupled AdamW-style weight decay and AMSGrad running-maximum preconditioner in the evaluated default implementation |

SR-Adam is not another name for AdamW (AMSGrad). When its shrinkage gate is closed, its update reduces to AdamW (AMSGrad).

## Changes applied

- Added the canonical definitions to the empirical-evaluation section.
- Reworded the algorithm description so the gate-closed equivalence is explicitly to AdamW (AMSGrad).
- Clarified that the controlled-noise paired difference is standard AdamW (AMSGrad disabled) minus SR-Adam.
- Clarified that the batch-size experiment compares AdamW (AMSGrad) with SR-Adam.
- Refreshed regression, tabular classification, and label-noise tables from `sradam-selective-20261118-01`.
- Retained the three GCN table rows as historical results and labelled them as not rerun in the selective reproduction.
- Updated the two Logistic variance-ratio medians to 1.603 and 1.569.
- Refreshed `els-paper/fig_noise_sweep.pdf` from the generated selective-run figure.
- Removed the stale 46/78 aggregate from the abstract and marked the win-rate figure as historical.
- Qualified controlled-noise significance as unadjusted paired t-tests; none of the eleven comparisons survives Holm correction.
- Replaced the historical framing of both dimension-sweep tables with the current-code common-LR rerun (38/42 wins) and the current tuned run (24/42 wins), and documented the strong sensitivity of the logistic results to the learning-rate protocol.
- Audited every numerical table except the historical GCN rows and the CNN/ResNet table; corrected the variance-estimator table to match the stored clipped Monte Carlo output and added a complete table-provenance audit.

## Updated tabular results

The refreshed regression table compares standard AdamW with SR-Adam:
- Linear regression: SR-Adam wins 3/5 settings.
- MLP regression: SR-Adam wins 4/5 settings.
- No regression difference survives Holm correction.

The refreshed clean tabular classification table compares standard AdamW with SR-Adam:
- SR-Adam wins Digits logistic, Breast Cancer logistic, and Ionosphere logistic.
- Standard AdamW wins Breast Cancer MLP and Iris logistic.

The refreshed label-noise table compares standard AdamW with SR-Adam:
- Digits: SR-Adam is behind on clean labels and ahead at all tested nonzero flip rates; maximum gain is 4.6 percentage points.
- Breast Cancer: mixed; SR-Adam loses at flip rates 0.2 and 0.3.
- None of the updated noise-sweep differences survives Holm correction.

## Current validation status

1. The common-LR dimension sweep was rerun on 2026-11-19 with the current code, five seeds and 800 steps. The output was committed as `ff85a68839bbf28356754a1a6515216d841a4c7f` on `experiments/sradam-full-rerun-20261116`.
2. The manuscript source has been updated with the two dimension-sweep protocols, Holm-adjusted counts, explicit optimizer labels, corrected variance-table values, batch-study step count, and expanded provenance.
3. `code/stats_tests.py` now treats the common-LR dimension sweep as a separate statistical family on both branches. The experiment branch includes this change in commit `86759a3`; pull it and regenerate `out/stats_tests.md` and `out/stats_tests.json` locally.
4. The manuscript PDF has not yet been rebuilt or visually inspected.
5. The GCN rows and CNN/ResNet table remain unchanged and retain their earlier provenance, as requested.

## Detailed table audit

See [`TABLE_AUDIT_2026-11-19.md`](TABLE_AUDIT_2026-11-19.md) for the table-by-table source comparison, corrected values, optimizer protocols, statistical counts and remaining validation items.

