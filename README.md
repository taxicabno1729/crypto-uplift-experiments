# crypto-uplift-experiments

Causal inference on on-chain events — **difference-in-differences** and **uplift modelling** — validated against a synthetic data-generating process with a *known* treatment effect, so every estimate is checkable against ground truth.

## Why

Three target roles (prop-trading / fraud-risk DS) probe causal-inference and experimentation skills (A/B, diff-in-diff, uplift / Qini). This repo evidences that claim with runnable code, not just a CV line.

## Methods

| Problem | Method | File |
|---|---|---|
| Event effect (protocol change / airdrop / listing → wallet activity) | Difference-in-differences (2×2 means + OLS interaction) | `src/did.py` |
| Targeted airdrop with heterogeneous effect | Two-model / T-learner uplift + Qini curve | `src/uplift.py` |
| Ground-truth DGP (confounded treatment, known ATE) | synthetic panel + cross-section | `src/dgp.py` |

The DGP bakes in `TRUE_ATE = 12.0` and a confounder (wallet size correlates with treatment), so a naive post-period comparison is biased and DiD recovers the true effect — the point is a *checkable* result.

## Quick start

```bash
pip install -r requirements.txt
python src/dgp.py                 # writes data/panel.csv, data/uplift.csv
python src/did.py                 # prints TRUE_ATE vs DiD estimates
python src/uplift.py              # prints ATE + corr(pred, true uplift)
python src/validate_experiments.py --data data/panel.csv --kind panel
pytest -q                         # estimators must recover ground truth
streamlit run app/dashboard.py    # DiD metrics + Qini curve
```

## Result (synthetic, reproducible)

- DiD recovers the planted ATE within tolerance (see `tests/test_experiments.py`).
- T-learner per-wallet uplift correlates positively with the known `true_uplift`.
- Qini curve shows targeting lift over random assignment.

## Structure

```
src/dgp.py                   synthetic DGP with known ground truth
src/did.py                   difference-in-differences
src/uplift.py                T-learner uplift + Qini
src/validate_experiments.py  data-quality gate (CI)
notebooks/                   did_experiment, uplift_experiment
app/dashboard.py             Streamlit: DiD metrics + Qini
tests/test_experiments.py    pytest — recovers ground truth
.github/workflows/ci.yml     pytest on push
```
