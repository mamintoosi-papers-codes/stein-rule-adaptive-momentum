# Manuscript table audit — 2026-11-19

Manuscript branch: `revision/optimizer-labels-20261119`  
Experiment branch: `experiments/sradam-full-rerun-20261116`  
Experiment results commit: `ff85a68839bbf28356754a1a6515216d841a4c7f`  
Experiment statistical-audit code commit: `86759a3c13b85637d3dcc646ceb851d14588bd9d`

Scope: every numerical table in `els-paper/cas-article.tex`, excluding the three historical GCN rows in the classification table and the ResNet-18/CIFAR-10 table, as requested. The GCN rows and CNN table were not changed.

## Audit summary

| Manuscript table | Source artifact | Result |
|---|---|---|
| `tab:risk_snr` | `out/simulation_results.json`, Study A | Matches the seven displayed SNR rows to displayed precision. |
| `tab:variance` | `out/simulation_results.json`, Study B | **Corrected.** The previous LaTeX values did not match the stored clipped Monte Carlo means at later iterations. |
| `tab:effdim` | `out/simulation_results3.json`, SNR (=4) | Matches the six displayed effective-dimension rows to displayed precision. |
| `tab:heavy` | `out/simulation_results.json`, Study D | Matches all six degrees-of-freedom rows to displayed precision. |
| `tab:variance_ratio` | Selective bundle `out/log_variance_ratio.json` | Matches the reported medians, ranges and out-of-window counts. |
| `tab:opt_noise` | Selective bundle `out/simulation_noise.json` | Table values and paired (t)-statistics match. The standard-AdamW column is now labelled explicitly. |
| `tab:batch` | `out/simulation_batch.json` and `out/simulation_batch_per_seed.json` | All seven rows match; the caption now records 1500 steps. |
| `tab:reg` | Selective bundle `out/paper_tables.json` and `tab_regression.tex` | All ten displayed rows match. The Protein task was skipped by the loader (`error="protein"`) and is not included in the table. |
| `tab:clf` | Selective bundle `out/paper_tables.json` and `tab_classification.tex` | The five tabular rows match. The three GCN rows remain historical and unchanged. |
| `tab:noise` | Selective bundle `out/noise_sweep.json` and `tab_noise.tex` | All 19 rows match: nine regression and ten classification conditions. |
| `tab:dim_sweep_common` | `out/path4_dim_sweep_common.json` | **Refreshed** from the 2026-11-19 current-code common-LR run. |
| `tab:dim_sweep` | `out/path4_dim_sweep.json` | Values retained from the current five-seed, 800-step tuned run; caption and interpretation refreshed. |

## Important corrections

### Variance-estimator table

The stored Study B output applies zero clipping to both simulated statistics. The previous manuscript table did not reproduce the stored clipped means at later iterations. The table now uses:

| (t) | Uncorrected | Corrected | Untruncated (1-\phi_t(0.9)) |
|---:|---:|---:|---:|
| 2 | 0.4991 | 1.0010 | 0.4986 |
| 3 | 0.6642 | 1.0000 | 0.6642 |
| 5 | 0.7965 | 1.0012 | 0.7956 |
| 10 | 0.8918 | 1.0008 | 0.8910 |
| 20 | 0.9338 | 1.0010 | 0.9328 |
| 40 | 0.9492 | 1.0036 | 0.9458 |
| 60 | 0.9523 | 1.0055 | 0.9472 |
| (infty) | 0.9474 | 1.0000 | 0.9474 |

The text now distinguishes the untruncated theoretical expectation from the zero-clipped simulation. The small upward deviations in the corrected statistic are not described as exact unbiasedness of the implemented clipped estimator.

### Dimension sweep: two protocols, not one result

The current-code common-LR run has 42 rows, five seeds and 800 steps. All three optimisers use LR (0.02) on quadratic problems and (0.03) on logistic problems. Standard AdamW (AMSGrad disabled) versus SR-Adam gives 38 wins for SR-Adam and four losses, all at Gaussian (	au=4), (p\in\{10,20,50,400\}). None of the four losses is nominally significant.

The tuned run has 24 SR-Adam wins and 18 losses. The 28 quadratic cells are numerically identical in the two protocols. The 14 logistic cells differ: common-LR uses (0.03) for all optimisers, while tuning selects (0.01) for standard AdamW and AdamW (AMSGrad) and (0.03) for SR-Adam. Thus SR-Adam wins all 14 logistic cells under common-LR and loses all 14 under optimizer-specific tuning.

Using paired (t)-tests and Holm correction across the 42 cells in each protocol:

- Common-LR: 25 nominally significant cells; 14 remain significant after Holm correction, all favouring SR-Adam.
- Per-optimizer tuning: 29 nominally significant cells; 17 remain significant after Holm correction, seven favouring SR-Adam and ten favouring standard AdamW.

The manuscript now reports the protocol sensitivity and does not combine the two win counts into one aggregate claim. The common-LR values are also retained as a separate protocol family in `code/stats_tests.py`, so the statistical report can be regenerated with both protocols.

## Other verified details

- `tab:variance_ratio`: quadratic (β_1)-window median 1.471, range [1.029, 2.002], 2/595 outside [0.5, 2]; matched median 1.207, 0/595 outside. Logistic medians 1.603 and 1.569; neither has out-of-window probes.
- `tab:batch`: the mean successive noise-trace ratio for each doubling of batch size is 1.856, consistent with the text's rounded 1.86. The paired comparison is specifically AdamW (AMSGrad) versus SR-Adam.
- `tab:opt_noise`: the quadratic arm uses five seeds and 3000 steps; the logistic arm uses three seeds and 2000 steps. The JSON's top-level metadata only records the quadratic defaults, but the per-row paired-array lengths and `code/simulation_noise.py` confirm the separate logistic settings.
- `tab:reg`: the selective output contains a skipped Protein row; the five successfully evaluated datasets in the manuscript are Diabetes, California Housing, Wine Quality, Linnerud and BlogFeedback.
- `tab:clf`: no inferential superiority claim is made for the five tabular classification rows. GCN results remain historical.
- The old aggregate win-rate figure is a figure, not a table. Its caption remains historical and it is not used as an aggregate performance claim.

## Remaining validation

1. Rebuild `els-paper/cas-article.pdf` from the revised source and inspect it visually. The tracked PDF has not been rebuilt by this audit.
2. Pull the latest experiment-branch commit (`86759a3`) and run `code/stats_tests.py` locally; then review and commit only the regenerated `out/stats_tests.md` and `out/stats_tests.json`. The script now reports the common-LR family separately using the same stored paired-(t) method as the tuned family.
3. The selective bundle's `log_variance_ratio.json` preserves the summary statistics (counts, medians, ranges and out-of-window counts), not the full per-time-point trajectories. The table is verified against those stored summaries; exact point-level reconstruction would require retaining or rerunning the trajectory output.

## Build command

From the Linux worktree:

```bash
cd /data/git/mamintoosi-papers-codes/risk-optimal-momentum-fullrun/els-paper
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
bibtex cas-article
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
```
