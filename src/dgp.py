"""Synthetic data-generating process (DGP) with a KNOWN treatment effect.

The point of a synthetic DGP is that the true causal effect is baked in, so any
estimator (DiD, uplift) can be checked against ground truth. Here the event is a
protocol change / airdrop / listing that lifts treated wallets' on-chain activity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Ground-truth parameters — estimators should recover these.
TRUE_ATE = 12.0           # average treatment effect on post-event activity
BASE_ACTIVITY = 50.0      # baseline wallet activity (txns/period)
TIME_TREND = 5.0          # common shock affecting ALL wallets post-event


def generate_panel(n_wallets: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Two-period panel (pre/post event) for difference-in-differences.

    Treatment is confounded with a baseline covariate so a naive post-period
    comparison is biased; DiD removes the time-invariant wallet effect and the
    common time trend, recovering TRUE_ATE.
    """
    rng = np.random.default_rng(seed)

    # Covariate: wallet "size" — bigger wallets are more likely to be treated.
    size = rng.normal(0.0, 1.0, n_wallets)
    propensity = 1.0 / (1.0 + np.exp(-size))
    treated = rng.binomial(1, propensity).astype(int)

    # Time-invariant wallet fixed effect (confounder: correlates with size).
    wallet_fe = 10.0 * size + rng.normal(0.0, 3.0, n_wallets)

    rows = []
    for period in (0, 1):  # 0 = pre-event, 1 = post-event
        noise = rng.normal(0.0, 4.0, n_wallets)
        activity = BASE_ACTIVITY + wallet_fe + noise
        if period == 1:
            activity = activity + TIME_TREND  # common shock to everyone
            activity = activity + TRUE_ATE * treated  # the causal effect
        for i in range(n_wallets):
            rows.append(
                {
                    "wallet_id": f"0x{i:040x}",
                    "period": period,
                    "post": period,
                    "treated": int(treated[i]),
                    "size": float(size[i]),
                    "activity": float(activity[i]),
                }
            )
    return pd.DataFrame(rows)


def generate_uplift(n_wallets: int = 5000, seed: int = 7) -> pd.DataFrame:
    """Cross-section with heterogeneous treatment effect for uplift modelling.

    Treatment (e.g. a targeted airdrop) is randomised, so the ATE is unbiased by
    simple difference-in-means, but the EFFECT VARIES with covariates — that is
    what a T-learner should recover.
    """
    rng = np.random.default_rng(seed)

    age = rng.uniform(0, 1, n_wallets)        # wallet age (normalised)
    balance = rng.uniform(0, 1, n_wallets)    # normalised balance
    treated = rng.binomial(1, 0.5, n_wallets)  # randomised assignment

    baseline = 20.0 + 15.0 * age + 10.0 * balance
    # Heterogeneous uplift: strongest for young, high-balance wallets.
    true_uplift = 8.0 * (1.0 - age) * balance
    noise = rng.normal(0.0, 3.0, n_wallets)
    outcome = baseline + true_uplift * treated + noise

    return pd.DataFrame(
        {
            "wallet_id": [f"0x{i:040x}" for i in range(n_wallets)],
            "age": age,
            "balance": balance,
            "treated": treated.astype(int),
            "outcome": outcome,
            "true_uplift": true_uplift,  # ground truth — for evaluation only
        }
    )


if __name__ == "__main__":
    panel = generate_panel()
    uplift = generate_uplift()
    panel.to_csv("data/panel.csv", index=False)
    uplift.to_csv("data/uplift.csv", index=False)
    print(f"Wrote panel ({len(panel)} rows), uplift ({len(uplift)} rows)")
    print(f"TRUE_ATE = {TRUE_ATE}")
