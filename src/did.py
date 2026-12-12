"""Difference-in-differences estimator for event studies on wallet activity."""
from __future__ import annotations

import numpy as np
import pandas as pd


def did_means(df: pd.DataFrame) -> dict:
    """Classic 2x2 difference-in-differences via group means.

    Returns the four cell means plus the DiD estimate:
        DiD = (treated_post - treated_pre) - (control_post - control_pre)
    """
    cells = df.groupby(["treated", "post"])["activity"].mean().unstack()
    treated_pre = cells.loc[1, 0]
    treated_post = cells.loc[1, 1]
    control_pre = cells.loc[0, 0]
    control_post = cells.loc[0, 1]
    did = (treated_post - treated_pre) - (control_post - control_pre)
    return {
        "treated_pre": float(treated_pre),
        "treated_post": float(treated_post),
        "control_pre": float(control_pre),
        "control_post": float(control_post),
        "did_estimate": float(did),
    }


def did_regression(df: pd.DataFrame) -> dict:
    """DiD via OLS: activity ~ treated + post + treated:post.

    The interaction coefficient is the DiD estimate. Uses statsmodels if
    available, otherwise a closed-form normal-equations fallback (numpy only).
    """
    y = df["activity"].to_numpy()
    t = df["treated"].to_numpy()
    p = df["post"].to_numpy()
    inter = t * p

    try:
        import statsmodels.api as sm

        X = sm.add_constant(np.column_stack([t, p, inter]))
        model = sm.OLS(y, X).fit()
        return {
            "did_estimate": float(model.params[3]),
            "std_err": float(model.bse[3]),
            "p_value": float(model.pvalues[3]),
            "backend": "statsmodels",
        }
    except ImportError:
        X = np.column_stack([np.ones_like(y, dtype=float), t, p, inter])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = len(y) - X.shape[1]
        sigma2 = float(resid @ resid) / dof
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = float(np.sqrt(cov[3, 3]))
        return {
            "did_estimate": float(beta[3]),
            "std_err": se,
            "p_value": None,
            "backend": "numpy",
        }


if __name__ == "__main__":
    from dgp import TRUE_ATE, generate_panel

    panel = generate_panel()
    means = did_means(panel)
    reg = did_regression(panel)
    print(f"TRUE_ATE        = {TRUE_ATE}")
    print(f"DiD (means)     = {means['did_estimate']:.3f}")
    print(f"DiD (regression)= {reg['did_estimate']:.3f} (±{reg['std_err']:.3f}, {reg['backend']})")
