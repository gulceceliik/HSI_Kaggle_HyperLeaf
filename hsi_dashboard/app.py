import pandas as pd
import plotly.express as px
import streamlit as st

from data import load_runs, metrics

SPLITS = ["train", "val", "test"]

st.set_page_config(page_title="HSI model runs", layout="wide")
st.title("HSI model runs")

root = st.sidebar.text_input("Runs folder", "runs")
st.sidebar.button("Reload runs")  # any click reruns the script and rereads disk

runs, errors = load_runs(root)
for err in errors:
    st.warning(f"Skipped {err}")
table = metrics(runs) if runs else pd.DataFrame()
if table.empty:
    st.info("No labeled runs found. Call log_run() or run make_demo.py.")
    st.stop()

target = st.sidebar.selectbox("Target", sorted(table.target.unique()))
metric = st.sidebar.radio("Metric", ["RMSE", "MSE"])
types = sorted(table.model.unique())
chosen = st.sidebar.multiselect("Model types", types, default=types)
view = table[(table.target == target) & table.model.isin(chosen)]
if view.empty:
    st.info("Select a model type that has results for this target.")
    st.stop()

compare, scatter, curves = st.tabs(["Compare", "Predicted vs true", "Training curves"])
labels = {i: f"{r['name']} ({i[:15]})" for i, r in runs.items()}
ids = list(view.run_id.unique())

with compare:
    wide = view.pivot(index="run_id", columns="split", values=metric)
    wide = wide[[s for s in SPLITS if s in wide]]
    if "val" in wide:
        wide = wide.sort_values("val")
    info = pd.DataFrame({"run": [runs[i]["name"] for i in wide.index],
                         "model": [runs[i]["model_type"] for i in wide.index]},
                        index=wide.index)
    params = pd.DataFrame([runs[i]["hparams"] for i in wide.index], index=wide.index)
    full = pd.concat([info, wide, params.add_prefix("hp: ").astype(str)], axis=1)
    st.caption(f"{metric} for {target}. Lower is better. Sorted by validation score; "
               "pick models on val and keep test for the final report.")
    st.dataframe(full, hide_index=True)
    st.download_button("Download table as CSV", full.to_csv(index=False),
                       f"{target}_{metric}.csv")

with scatter:
    run_id = st.selectbox("Run", ids, format_func=labels.get, key="scatter_run")
    p = runs[run_id]["preds"]
    p = p[p.target == target].dropna(subset=["y_true", "y_pred"])
    fig = px.scatter(p, x="y_true", y="y_pred", color="split",
                     hover_data=["sample_id"], opacity=0.6,
                     category_orders={"split": SPLITS},
                     labels={"y_true": "True", "y_pred": "Predicted"})
    if not p.empty:
        lo, hi = p[["y_true", "y_pred"]].min().min(), p[["y_true", "y_pred"]].max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                      line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig)

with curves:
    with_hist = [i for i in ids if runs[i]["history"] is not None]
    picked = st.multiselect("Runs", with_hist, default=with_hist[:3],
                            format_func=labels.get)
    log_y = st.checkbox("Log scale", value=True)
    if picked:
        h = pd.concat([runs[i]["history"].assign(run=labels[i]) for i in picked])
        h = h.melt(id_vars=["epoch", "run"], var_name="curve", value_name="loss")
        fig = px.line(h, x="epoch", y="loss", color="run", line_dash="curve",
                      log_y=log_y)
        st.plotly_chart(fig)
        st.caption("Curves show the loss exactly as logged, across all targets. "
                   "The target filter does not apply here.")
    else:
        st.info("Select a run with a history. PLS runs have none.")
