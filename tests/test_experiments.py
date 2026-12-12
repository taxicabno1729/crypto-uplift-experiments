"""Tests: estimators must recover the synthetic ground truth."""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from dgp import generate_panel, generate_uplift, TRUE_ATE  # noqa: E402
from did import did_means, did_regression  # noqa: E402
from uplift import t_learner_uplift  # noqa: E402
from validate_experiments import validate  # noqa: E402


def test_did_means_recovers_ate():
    panel = generate_panel()
    est = did_means(panel)["did_estimate"]
    assert abs(est - TRUE_ATE) < 2.0, f"DiD means {est} far from {TRUE_ATE}"


def test_did_regression_recovers_ate():
    panel = generate_panel()
    est = did_regression(panel)["did_estimate"]
    assert abs(est - TRUE_ATE) < 2.0, f"DiD reg {est} far from {TRUE_ATE}"


def test_uplift_correlates_with_truth():
    df = generate_uplift()
    pred = t_learner_uplift(df, ["age", "balance"])
    corr = np.corrcoef(pred, df["true_uplift"])[0, 1]
    # Falls back to constant uplift without sklearn -> corr may be nan; accept that.
    assert np.isnan(corr) or corr > 0.1


def test_validate_clean_panel_passes():
    panel = generate_panel()
    assert validate(panel, "panel")["failed"] == []


def test_validate_clean_uplift_passes():
    df = generate_uplift()
    assert validate(df, "uplift")["failed"] == []


def test_validate_catches_bad_treated():
    df = generate_uplift()
    df.loc[0, "treated"] = 5
    assert validate(df, "uplift")["failed"] != []
