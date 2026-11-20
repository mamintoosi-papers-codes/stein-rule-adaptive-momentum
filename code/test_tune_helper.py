"""Regression tests for the shared hyperparameter-tuning helper."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tune_helper


def make_args(**overrides):
    values = dict(
        lr_grid="0.01,0.1",
        beta1_grid=None,
        wd_grid=None,
        tune_seed_start=101,
        tune_seeds=2,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class TuneHelperTests(unittest.TestCase):
    def test_tuning_selects_each_optimizer_and_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tune_helper, "OUT", Path(tmp)):
                def pilot(cfg, seed):
                    return (cfg["lr"] - 0.1) ** 2 + (seed - 101) * 0.001

                report, chosen = tune_helper.run_tuning(
                    make_args(), ["adamw", "sradam"], pilot, tag="smoke_tuning"
                )

            self.assertEqual(set(chosen), {"adamw", "sradam"})
            self.assertAlmostEqual(chosen["adamw"]["lr"], 0.1)
            self.assertAlmostEqual(chosen["sradam"]["lr"], 0.1)
            self.assertEqual(len(report), 4)
            self.assertTrue(all(row["score"] is not None for row in report))
            self.assertTrue(all(row["errors"] == [] for row in report))

            payload = json.loads(
                (Path(tmp) / "smoke_tuning_tune.json").read_text()
            )
            self.assertEqual(payload["meta"]["tune_seeds"], [101, 102])
            self.assertEqual(set(payload["chosen"]), {"adamw", "sradam"})

    def test_all_failed_trials_raise_instead_of_reusing_a_stale_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tune_helper, "OUT", Path(tmp)):
                def pilot(cfg, seed):
                    if cfg["opt"] == "sradam":
                        raise RuntimeError("intentional smoke-test failure")
                    return 1.0

                with self.assertRaisesRegex(
                    RuntimeError, "optimizer 'sradam'"
                ):
                    tune_helper.run_tuning(
                        make_args(lr_grid="0.01"),
                        ["adamw", "sradam"],
                        pilot,
                        tag="smoke_tuning_failure",
                    )


if __name__ == "__main__":
    unittest.main()
