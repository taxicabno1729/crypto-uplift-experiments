"""Uplift modelling via the two-model / T-learner approach."""
from __future__ import annotations

import numpy as np
import pandas as pd


def t_learner_uplift(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Two-model (T-learner) uplift.

    Fit one model on the treated group and one on the control group, then the
    per-unit uplift is the difference of their predictions on every unit.
    Falls back to group-mean uplift if scikit-learn is unavailable.
    """
    X = df[features].to_numpy()
    y = df["outcome"].to_numpy()
    t = df["treated"].to_numpy()

    try:
        from sklearn.ensemble import GradientBoostingRegressor

        m_t = GradientBoostingRegressor(random_state=0).fit(X[t == 1], y[t == 1])
        m_c = GradientBoostingRegressor(random_state=0).fit(X[t == 0], y[t == 0])
        return m_t.predict(X) - m_c.predict(X)
    except ImportError:
        uplift = y[t == 1].mean() - y[t == 0].mean()
        return np.full(len(df), uplift)


def qini_curve(uplift: np.ndarray, outcome: np.ndarray, treated: np.ndarray, bins: int = 20):
    """Qini curve points — cumulative incremental gain as more units are targeted.

    Returns (fractions, qini_values). Higher area under the curve = better
    targeting than random.
    """
    order = np.argsort(-uplift)
    outcome = outcome[order]
    treated = treated[order]
    n = len(outcome)

    fractions, qini = [0.0], [0.0]
    for b in range(1, bins + 1):
        k = int(n * b / bins)
        t_resp = outcome[:k][treated[:k] == 1].sum()
        c_resp = outcome[:k][treated[:k] == 0].sum()
        n_t = max((treated[:k] == 1).sum(), 1)
        n_c = max((treated[:k] == 0).sum(), 1)
        q = t_resp - c_resp * (n_t / n_c)
        fractions.append(b / bins)
        qini.append(float(q))
    return fractions, qini


if __name__ == "__main__":
    from dgp import generate_uplift

    df = generate_uplift()
    pred = t_learner_uplift(df, ["age", "balance"])
    corr = np.corrcoef(pred, df["true_uplift"].to_numpy())[0, 1]
    ate = pred.mean()
    print(f"Estimated ATE          = {ate:.3f}")
    print(f"True mean uplift        = {df['true_uplift'].mean():.3f}")
    print(f"corr(pred, true uplift) = {corr:.3f}")
