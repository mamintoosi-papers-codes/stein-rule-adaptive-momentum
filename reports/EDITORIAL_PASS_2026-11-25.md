# Editorial pass of 2026-11-25

Scope: the three commits made in this pass, `46446fe`, `ce8b060` and `9abfb88`
(`55a6168..9abfb88` on `main`). All manuscript edits are in
`els-paper/cas-article.tex` with the rebuilt `els-paper/cas-article.pdf`;
`ce8b060` also touched `.gitignore`. No experiment code was modified and no
result file tracked by git was altered.

| Commit | Summary | Files |
| --- | --- | --- |
| `46446fe` | Report the verified 49/78 paired win rate in the abstract | tex, pdf |
| `ce8b060` | Report the win tally in the Figure 8 caption; ignore latexmk state | tex, pdf, .gitignore |
| `9abfb88` | Rebuild the tuned dimension-sweep table from the stored results | tex, pdf |

## 1. Abstract (`46446fe`)

The closing sentences of the abstract described the empirical picture only
qualitatively ("shows several ..."). They now state the aggregate computed from
the stored results, and the claim about where the gains concentrate is kept
immediately after it:

> Across the five experiment families, SR-Adam wins 49 of 78 paired settings
> (62.8%), with no ties and 29 losses; its gains concentrate in estimation-heavy
> and noise-corrupted settings, particularly controlled quadratic problems under
> Gaussian and Student noise.

Consistency checks performed on the abstract: 49 + 29 = 78; 49/78 = 62.82%,
which rounds to the printed 62.8%; "five experiment families" matches the five
bars of Figure 8; ties are excluded from the numerator and are
zero, so the "no ties" clause does not change the denominator.

## 2. Figure 8 caption and repository hygiene (`ce8b060`)

The caption of `fig:regime_win` (physical page 20, printed "Page 19 of 27") now
names the five families in bar order and reports the same tally as the abstract,
including per-family wins:

> ... dimension sweep, real linear regression, label/target noise, graphs (GCN),
> and tabular classification. Across the five families SR-Adam wins 49 of 78
> paired settings (62.8%), with no ties and 29 losses; by family, in that order,
> it wins 24 of 42, 3 of 5, 13 of 19, 6 of 7 and 3 of 5.

The rendered figure was inspected and the bars agree with those counts
(24W/0T/18L, 3W/0T/2L, 13W/0T/6L, 6W/0T/1L, 3W/0T/2L). The caption is
deliberately descriptive: it still states that ties are not counted as wins and
that the summary is not a significance test.

`.gitignore` gained `els-paper/*.fdb_latexmk` and `els-paper/*.fls`, the two
latexmk state files that the build leaves behind. `git check-ignore -v` confirms
both patterns match.

## 3. Dimension-sweep reconciliation (`9abfb88`)

### 3.1 What was wrong

Table 13 (`tab:dim_sweep`, per-optimiser tuning) is hand-written in the `.tex`;
no script emits it. Compared with `out/path4_dim_sweep.json` (42 rows, `ps =
[10,20,50,100,200,400,500]`, seeds 1--5, 800 steps, created 2026-11-20 16:59),
**28 of its 42 cells disagreed**. The pattern was systematic rather than random:

* the `tau = 1` column was negative at all seven dimensions in the table, while
  the data are positive at all seven;
* the Student-$t$ column was likewise negative throughout, while the data are
  positive throughout;
* the flip-0.4 column was large and positive in the table (up to +4.132) while
  the data are negative at all seven dimensions (down to -1.124);
* the `tau = 0.1` entries used the wrong magnitudes.

The `tau = 4` and flip-0.2 columns were already correct. The prose of
Section 9.3.2 and Figure 8 were built from the JSON, not from the table, which
is how the contradiction was noticed: the printed table implied that SR-Adam
lost the Gaussian and Student-$t$ settings that the text says it wins.

### 3.2 Regenerating the common-step-size arm

Table 12 (`tab:dim_sweep_common`) cites `out/path4_dim_sweep_common.json`, which
did not exist in the repository. The arm was regenerated with the same driver
and the same protocol as the tuned arm:

```
python -u code/path4_dim_sweep.py --common-lr --seeds 5 \
    --ps 10,20,50,100,200,400,500
```

The explicit flags matter: the script's defaults are three seeds and a `ps` grid
without 400, so the defaults would not have matched the paper's protocol. The
run took 218.5 s and wrote `out/path4_dim_sweep_common.json` (42 rows, seeds
1--5, 800 steps, `common_lr: true`, created 2026-11-25 22:47) and the copy under
`reports/REPORT_for_Arashi/`. Both directories are gitignored, so these files
stay local, as with the other stored results.

The regenerated numbers reproduce the printed Table 12 cell for cell, including
the four-decimal display for sub-0.001 gaps. No edit to Table 12 was needed.

### 3.3 Edits made

Table 13 was rewritten from `out/path4_dim_sweep.json`, with the existing
formatting conventions kept (three decimals, `\bm{}` on positive gaps). The
quadratic columns are now numerically identical to Table 12 — which is the
fact the prose states — and the logistic columns changed sign:

| p | tau=0.1 | tau=1 | tau=4 | Student-t | flip 0.2 | flip 0.4 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.002 | 0.010 | -0.016 | 0.006 | -0.005 | -0.008 |
| 20 | 0.006 | 0.019 | -0.082 | 0.009 | -0.014 | -0.015 |
| 50 | 0.013 | 0.037 | -0.143 | 0.038 | -0.023 | -0.031 |
| 100 | 0.027 | 0.140 | 0.219 | 0.099 | -0.062 | -0.091 |
| 200 | 0.040 | 0.179 | 0.147 | 0.116 | -0.144 | -0.213 |
| 400 | 0.095 | 0.521 | -0.395 | 0.339 | -0.572 | -0.673 |
| 500 | 0.111 | 0.621 | 0.383 | 0.400 | -0.919 | -1.124 |

### 3.4 Prose checks

The prose was checked against both JSON files and needed no change:

* **38 of 42** common-step-size wins; the four exceptions are the `tau = 4`
  Gaussian cells at p in {10, 20, 50, 400}, with |t| <= 1.34, so the printed
  "|t| <= 1.35" holds.
* **24 of 42** tuned wins: 7 at `tau = 0.1`, 7 at `tau = 1`, 7 Student-$t$,
  3 of 7 at `tau = 4` (p = 100, 200, 500), none of the 14 logistic cells.
* **"Agree exactly on all 28 quadratic cells"** is literally true: the paired
  gaps are bit-identical between the two JSONs, because tuning selects 0.02 for
  every quadratic optimiser, the shared default.
* **14 Holm-significant** common-step-size cells, all favouring SR-Adam, versus
  **17** under tuning (7 favouring SR-Adam, 10 favouring standard AdamW). These
  counts were recomputed from the `t_stat` fields with Holm correction across
  the 42 cells and match the text.
* The 49/78 aggregate in the abstract and Figure 8 is carried by the tuned
  results, which are unchanged, so it is unaffected.

## 4. Verification

* `latexmk -pdf -interaction=nonstopmode -halt-on-error cas-article.tex` exited
  0 with zero errors; the 25 over/underfull-box warnings are pre-existing.
* The PDF remains 28 physical pages (27 numbered).
* Page 20 (physical) was rendered and inspected: Tables 12 and 13 sit side by
  side, both fit the column, and the values match the JSON.
* Only `els-paper/cas-article.tex` and `els-paper/cas-article.pdf` were staged
  in `9abfb88`; no result file or build artifact was committed.

## 5. Open items

1. **The tables are still hand-maintained.** Nothing prevents the next edit of
   a result file from leaving Tables 12/13 stale again. Emitting both tabulars
   from `path4_dim_sweep.py`, or adding a check that compares the printed cells
   with the JSONs, would remove the failure mode. `code/stats_tests.py` already
   contains reconciliation logic that references
   `path4_dim_sweep_common.json`, but it is not wired into the build.
2. **Stored results are untracked.** `out/` and `reports/REPORT_for_Arashi/` are
   gitignored, so the data behind every table lives only on the machine that
   produced it. The provenance comments in the `.tex` therefore name files a
   fresh clone does not have.
3. **Commit-message footer.** `9abfb88` was committed without the
   "Generated with Codebuff" footer used by the two preceding commits. Fixing it
   would require rewriting already-pushed history, so it was left as is.
