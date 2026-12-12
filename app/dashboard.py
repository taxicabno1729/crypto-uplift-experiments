"""Streamlit dashboard: DiD estimate + uplift Qini curve."""
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from dgp import generate_panel, generate_uplift, TRUE_ATE  # noqa: E402
from did import did_means, did_regression  # noqa: E402
from uplift import t_learner_uplift, qini_curve  # noqa: E402

st.set_page_config(page_title="Crypto Uplift Experiments", page_icon="🧪", layout="wide")
st.title("🧪 Crypto Uplift Experiments")
st.caption("Causal inference on on-chain events: difference-in-differences + uplift modelling, validated against a synthetic DGP with known ground truth.")

tab1, tab2 = st.tabs(["Difference-in-Differences", "Uplift (T-Learner)"])

with tab1:
    st.subheader("Event study: protocol change / airdrop / listing")
    panel = generate_panel()
    means = did_means(panel)
    reg = did_regression(panel)
    c1, c2, c3 = st.columns(3)
    c1.metric("True ATE (ground truth)", f"{TRUE_ATE:.2f}")
    c2.metric("DiD (means)", f"{means['did_estimate']:.2f}")
    c3.metric("DiD (regression)", f"{reg['did_estimate']:.2f}", help=f"±{reg['std_err']:.2f} ({reg['backend']})")
    import pandas as pd
    chart = pd.DataFrame(
        {"control": [means["control_pre"], means["control_post"]],
         "treated": [means["treated_pre"], means["treated_post"]]},
        index=["pre", "post"],
    )
    st.line_chart(chart)

with tab2:
    st.subheader("Targeted airdrop: heterogeneous treatment effect")
    df = generate_uplift()
    pred = t_learner_uplift(df, ["age", "balance"])
    corr = float(np.corrcoef(pred, df["true_uplift"])[0, 1])
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated ATE", f"{pred.mean():.2f}")
    c2.metric("True mean uplift", f"{df['true_uplift'].mean():.2f}")
    c3.metric("corr(pred, true)", f"{corr:.3f}")
    frac, qini = qini_curve(pred, df["outcome"].to_numpy(), df["treated"].to_numpy())
    import pandas as pd
    qdf = pd.DataFrame({"model": qini, "random": np.linspace(0, qini[-1], len(qini))}, index=frac)
    st.line_chart(qdf)
