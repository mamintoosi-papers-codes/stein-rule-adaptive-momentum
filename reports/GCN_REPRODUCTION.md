# Reproducing the seven GCN settings in the win/loss audit

Run from the repository root after installing the repository's Python
requirements and a PyTorch Geometric build compatible with the installed
PyTorch/CUDA version:

```bash
python scripts/run_gcn_audit.py
```

The runner reproduces the seven graph settings used by the manuscript tally:
Cora at label-noise levels 0.0, 0.3, and 0.5; CiteSeer and PubMed at 0.0 and
0.3. It uses the experiment drivers' documented defaults (Cora: five reported
seeds and 150 epochs; CiteSeer/PubMed: three reported seeds and 120 epochs),
and tunes each dataset's learning rates on two separate tuning seeds starting
at 101. The same five-point learning-rate grid is used for both optimizers;
the tuning score is validation accuracy with clean labels. The final metric is
mean test accuracy over the reported seeds.

The script redirects all JSON outputs, including tuning-grid records, to a
new timestamped directory under `out/gcn_audit_*/`. It does not overwrite the
existing `out/gnn_pilot_*.json` files or the regular tuning outputs. Planetoid
datasets are downloaded automatically by PyTorch Geometric if absent and are
cached under `data/`.

At completion, inspect `gcn_audit_summary.json`. It lists every setting,
the paired accuracy difference, its win/tie/loss classification, and whether
the rerun reproduces the previous manuscript graph tally of 6 wins, 0 ties,
and 1 loss. The full raw outputs and all tuning-grid scores are retained in
the same directory.

Important: this is a fresh rerun using the checked-in drivers and documented
defaults. Since the original untracked JSON files are not in the repository,
the rerun cannot by itself prove bit-for-bit identity with the historical
results. Compare the summary and tuning grids with any archived original
outputs if those are still available. Do not update the manuscript count
unless the seven rows and their protocol have been reviewed.
