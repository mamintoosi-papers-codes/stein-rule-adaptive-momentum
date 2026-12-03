#!/usr/bin/env python3
"""Re-run the seven GCN settings used by the manuscript win/loss audit.

The run is isolated under out/gcn_audit_<timestamp>/ and does not overwrite
out/gnn_pilot_*.json or the ordinary tuning files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return None


def classify(diff: float, adamw: float, sradam: float) -> str:
    tol = max(1e-9, 1e-6 * max(abs(adamw), abs(sradam)))
    if abs(diff) <= tol:
        return "tie"
    return "win" if diff > 0 else "loss"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cora-seeds", type=int, default=5)
    ap.add_argument("--cora-epochs", type=int, default=150)
    ap.add_argument("--planetoid-seeds", type=int, default=3)
    ap.add_argument("--planetoid-epochs", type=int, default=120)
    ap.add_argument("--tune-seeds", type=int, default=2)
    ap.add_argument("--tune-seed-start", type=int, default=101)
    args = ap.parse_args()

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "out" / f"gcn_audit_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    import torch
    import torch_geometric
    import tune_helper
    import gnn_pilot
    import gnn_pilot_planetoid

    # Redirect all generated results, including tuning grids, to this run folder.
    tune_helper.OUT = out_dir
    gnn_pilot.OUT = out_dir
    gnn_pilot_planetoid.OUT = out_dir

    manifest = {
        "created_utc": stamp,
        "git_revision": git_revision(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "output_directory": str(out_dir.relative_to(ROOT)),
        "protocol": {
            "comparison": "AdamW (AMSGrad disabled) vs SR-Adam",
            "metric": "mean test accuracy across the reported seeds",
            "tuning": "per dataset; validation accuracy at clean labels",
            "tuning_seeds": list(range(args.tune_seed_start,
                                       args.tune_seed_start + args.tune_seeds)),
            "learning_rate_grid": [0.001, 0.003, 0.01, 0.03, 0.1],
            "label_noise_levels": {
                "Cora": [0.0, 0.3, 0.5],
                "CiteSeer": [0.0, 0.3],
                "PubMed": [0.0, 0.3],
            },
            "reported_seeds": {
                "Cora": list(range(1, args.cora_seeds + 1)),
                "CiteSeer": list(range(1, args.planetoid_seeds + 1)),
                "PubMed": list(range(1, args.planetoid_seeds + 1)),
            },
            "epochs": {
                "Cora": args.cora_epochs,
                "CiteSeer": args.planetoid_epochs,
                "PubMed": args.planetoid_epochs,
            },
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    started = time.time()
    print(f"Repository: {ROOT}", flush=True)
    print(f"Output:     {out_dir}", flush=True)
    print("Starting Cora (3 noise settings)...", flush=True)
    sys.argv = [
        "gnn_pilot.py", "--seeds", str(args.cora_seeds),
        "--epochs", str(args.cora_epochs), "--tune",
        "--tune-seeds", str(args.tune_seeds),
        "--tune-seed-start", str(args.tune_seed_start),
    ]
    gnn_pilot.main()

    print("Starting CiteSeer and PubMed (2 settings each)...", flush=True)
    sys.argv = [
        "gnn_pilot_planetoid.py", "--names", "CiteSeer", "PubMed",
        "--seeds", str(args.planetoid_seeds),
        "--epochs", str(args.planetoid_epochs), "--tune",
        "--tune-seeds", str(args.tune_seeds),
        "--tune-seed-start", str(args.tune_seed_start),
    ]
    gnn_pilot_planetoid.main()

    files = ["gnn_pilot_cora.json", "gnn_pilot_planetoid.json"]
    rows = []
    for filename in files:
        payload = json.loads((out_dir / filename).read_text(encoding="utf-8"))
        rows.extend(payload["rows"])

    expected = {
        ("Cora", 0.0), ("Cora", 0.3), ("Cora", 0.5),
        ("CiteSeer", 0.0), ("CiteSeer", 0.3),
        ("PubMed", 0.0), ("PubMed", 0.3),
    }
    observed = {(r["dataset"], float(r["label_noise"])) for r in rows}
    if observed != expected or len(rows) != 7:
        raise RuntimeError(
            f"Expected exactly the seven manuscript GCN settings; "
            f"observed {len(rows)} rows: {sorted(observed)}"
        )

    outcomes = []
    for r in rows:
        result = classify(r["paired_diff"], r["adamw"], r["sradam"])
        outcomes.append({
            "dataset": r["dataset"],
            "label_noise": r["label_noise"],
            "adamw_test_accuracy_mean": r["adamw"],
            "sradam_test_accuracy_mean": r["sradam"],
            "paired_difference_sradam_minus_adamw": r["paired_diff"],
            "outcome": result,
        })
    counts = {k: sum(x["outcome"] == k for x in outcomes)
              for k in ("win", "tie", "loss")}
    summary = {
        "run_manifest": manifest,
        "elapsed_seconds": time.time() - started,
        "n_settings": len(outcomes),
        "counts": counts,
        "settings": outcomes,
        "matches_previous_manuscript_tally": counts == {
            "win": 6, "tie": 0, "loss": 1
        },
    }
    (out_dir / "gcn_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nGCN AUDIT SUMMARY", flush=True)
    for item in outcomes:
        print(
            f'{item["dataset"]:9s} noise={item["label_noise"]:.1f} '
            f'AdamW={item["adamw_test_accuracy_mean"]:.4f} '
            f'SR-Adam={item["sradam_test_accuracy_mean"]:.4f} '
            f'delta={item["paired_difference_sradam_minus_adamw"]:+.4f} '
            f'{item["outcome"].upper()}',
            flush=True,
        )
    print(f'WIN/TIE/LOSS: {counts["win"]}/{counts["tie"]}/{counts["loss"]}',
          flush=True)
    print(f"Matches previous 6/0/1 count: "
          f"{summary['matches_previous_manuscript_tally']}", flush=True)
    print(f"Saved audit files in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
