import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core
import ui

ui.setup("Data Explorer", "🔎")
df = core.load_data()
st.caption("AI4I 2020 Predictive Maintenance dataset (UCI): 10,000 synthetic machine records.")

k = st.columns(4)
k[0].metric("Rows", f"{len(df):,}")
k[1].metric("Failures", int(df.failure.sum()))
k[2].metric("Failure rate", f"{df.failure.mean()*100:.2f}%")
k[3].metric("Features", len(core.RAW))

t1, t2, t3, t4 = st.tabs(["Failure modes", "Distributions", "Raw data", "Extended dataset"])
with t1:
    modes = {core.FAILURE_MODES[m]: int(df[m].sum()) for m in core.FAILURE_MODES}
    fig = go.Figure(go.Bar(x=list(modes), y=list(modes.values())))
    fig.update_layout(title="Failures by mode", height=340, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Class imbalance (about 96.6% healthy) is why the model uses class weighting and is judged on recall/precision.")
with t2:
    feat = st.selectbox("Feature", list(core.RAW.values()))
    d = df.assign(outcome=df.failure.map({0: "Healthy", 1: "Failed"}))
    fig = px.histogram(d, x=feat, color="outcome", barmode="overlay", opacity=0.65, nbins=50,
                       color_discrete_map={"Healthy": "#2e9e5b", "Failed": "#d62f2f"})
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=20, b=0))
    st.plotly_chart(fig, width="stretch")
    corr = df[list(core.RAW.values()) + ["failure"]].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(title="Correlation", height=420, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
with t3:
    only = st.checkbox("Show failures only")
    st.dataframe(df[df.failure == 1] if only else df, width="stretch", hide_index=True)
with t4:
    ext_path = core.ROOT / "data" / "ai4i2020_extended.csv"
    if not ext_path.exists():
        st.warning("Extended dataset not found. Generate it with: python src/augment.py")
    else:
        ext = pd.read_csv(ext_path).rename(columns={**core.RAW, "Machine failure": "failure"})
        st.markdown(
            "The original 10,000 records plus **synthetic** records generated from the original data's statistics "
            "(means, spreads, correlations) with failure labels from the dataset's own failure rules. "
            "Synthetic rows are used for **training only**; the test set is original rows only.")
        summary = ext.groupby("source").agg(rows=("failure", "size"), failures=("failure", "sum"),
                                            failure_rate=("failure", "mean")).round(4)
        st.dataframe(summary, width="stretch")
        feat2 = st.selectbox("Compare feature (original vs synthetic)", list(core.RAW.values()), key="ext_feat")
        fig = px.histogram(ext, x=feat2, color="source", barmode="overlay", opacity=0.6, nbins=50,
                           histnorm="probability density",
                           color_discrete_map={"original": "#2e7bd6", "synthetic": "#e8742a"})
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, width="stretch")
        modes2 = ext.groupby("source")[list(core.FAILURE_MODES)].mean().T.round(4)
        modes2.index = [core.FAILURE_MODES[m] for m in modes2.index]
        st.markdown("**Failure-mode rate by source**")
        st.dataframe(modes2, width="stretch")
        st.download_button("Download extended dataset (CSV)", ext_path.read_bytes(), "ai4i2020_extended.csv", "text/csv")
