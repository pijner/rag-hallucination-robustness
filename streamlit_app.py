"""Streamlit visualization dashboard for hallucination detection experiments."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hallucination Detection", layout="wide")
st.title("Hallucination Detection Under Retrieval Corruption")
st.markdown(
    "Robustness and calibration of NLI and HalluciNot detectors under four retrieval "
    "corruption strategies at five severity levels, across gold and dense retrieval."
)

# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------
RESULT_FILES = {
    ("nli", "gold"): "results/nli_gold/results.json",
    ("nli", "dense"): "results/nli_dense/results.json",
    ("hallucinot", "gold"): "results/hallucinot_gold/results.json",
    ("hallucinot", "dense"): "results/hallucinot_dense/results.json",
}

STRATEGY_LABELS = {
    "distractor_injection": "Distractor Injection",
    "evidence_dropout": "Evidence Dropout",
    "contradictory_distractor": "Contradictory Distractor",
    "position_perturbation": "Position Perturbation",
}
STRATEGIES = list(STRATEGY_LABELS.keys())
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

COLORS = {
    ("nli", "gold"): "#1f77b4",
    ("nli", "dense"): "#aec7e8",
    ("hallucinot", "gold"): "#d62728",
    ("hallucinot", "dense"): "#f4a582",
}
LABELS = {
    ("nli", "gold"): "NLI (gold)",
    ("nli", "dense"): "NLI (dense)",
    ("hallucinot", "gold"): "HalluciNot (gold)",
    ("hallucinot", "dense"): "HalluciNot (dense)",
}


@st.cache_data
def load_all_results() -> pd.DataFrame:
    rows = []
    for (detector, retriever), path in RESULT_FILES.items():
        p = Path(path)
        if not p.exists():
            continue
        with open(p) as f:
            data = json.load(f)
        for r in data:
            if "error" in r:
                continue
            rows.append(
                {
                    "detector": detector,
                    "retriever": retriever,
                    "corruption": r["corruption"],
                    "level": r["corruption_level"],
                    "accuracy": r["accuracy"],
                    "f1": r["f1"],
                    "auroc": r["auroc"],
                    "auprc": r["auprc"],
                    "ece": r["ece"],
                    "brier": r["brier"],
                    "n_samples": r["n_samples"],
                }
            )
    return pd.DataFrame(rows)


df = load_all_results()

if df.empty:
    st.error("No results found. Run the experiment sweep first.")
    st.stop()

available_keys = {(r["detector"], r["retriever"]) for _, r in df.iterrows()}

# ---------------------------------------------------------------------------
# Section 1: Robustness Curves
# ---------------------------------------------------------------------------
st.header("Robustness Curves")

metric_choice = st.selectbox(
    "Metric",
    ["auroc", "accuracy", "f1", "auprc"],
    index=0,
    format_func=lambda x: x.upper(),
)

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=False)
axes = axes.flatten()

for ax, strategy in zip(axes, STRATEGIES):
    sub = df[df["corruption"] == strategy]
    for key in [
        ("nli", "gold"),
        ("nli", "dense"),
        ("hallucinot", "gold"),
        ("hallucinot", "dense"),
    ]:
        if key not in available_keys:
            continue
        det, ret = key
        row = sub[(sub["detector"] == det) & (sub["retriever"] == ret)].sort_values(
            "level"
        )
        if row.empty:
            continue
        ls = "-" if ret == "gold" else "--"
        ax.plot(
            row["level"],
            row[metric_choice],
            color=COLORS[key],
            linestyle=ls,
            marker="o",
            markersize=4,
            label=LABELS[key],
        )

    ax.set_title(STRATEGY_LABELS[strategy], fontsize=10, fontweight="bold")
    ax.set_xlabel("Corruption level $\\ell$", fontsize=8)
    ax.set_ylabel(metric_choice.upper(), fontsize=8)
    ax.set_xticks(LEVELS)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)

    if strategy == "evidence_dropout":
        ax.annotate(
            "fallback at $\\ell{=}1$",
            xy=(
                1.0,
                sub[sub["detector"] == "nli"][sub["retriever"] == "gold"]
                .sort_values("level")[metric_choice]
                .iloc[-1],
            ),
            xytext=(0.72, ax.get_ylim()[0] + 0.02 if ax.get_ylim()[1] > 0 else 0.5),
            fontsize=7,
            color="grey",
            arrowprops=dict(arrowstyle="->", color="grey", lw=0.8),
        )

handles, labels_leg = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels_leg,
    loc="lower center",
    ncol=4,
    fontsize=8,
    bbox_to_anchor=(0.5, -0.02),
)
fig.tight_layout(rect=[0, 0.06, 1, 1])
st.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------------------
# Section 2: Calibration
# ---------------------------------------------------------------------------
st.header("Calibration Under Distractor Injection")
st.markdown(
    "ECE and Brier score as distractor injection severity increases. "
    "Lower values indicate better-calibrated confidence scores."
)

fig2, (ax_ece, ax_brier) = plt.subplots(1, 2, figsize=(10, 4))

cal_strategy = "distractor_injection"
sub_cal = df[df["corruption"] == cal_strategy]

for ax, cal_metric in [(ax_ece, "ece"), (ax_brier, "brier")]:
    for key in [
        ("nli", "gold"),
        ("nli", "dense"),
        ("hallucinot", "gold"),
        ("hallucinot", "dense"),
    ]:
        if key not in available_keys:
            continue
        det, ret = key
        row = sub_cal[
            (sub_cal["detector"] == det) & (sub_cal["retriever"] == ret)
        ].sort_values("level")
        if row.empty:
            continue
        ls = "-" if ret == "gold" else "--"
        ax.plot(
            row["level"],
            row[cal_metric],
            color=COLORS[key],
            linestyle=ls,
            marker="o",
            markersize=4,
            label=LABELS[key],
        )
    ax.set_title(cal_metric.upper(), fontsize=10, fontweight="bold")
    ax.set_xlabel("Corruption level $\\ell$", fontsize=9)
    ax.set_ylabel(cal_metric.upper(), fontsize=9)
    ax.set_xticks(LEVELS)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)

handles, labels_leg = ax_ece.get_legend_handles_labels()
fig2.legend(
    handles,
    labels_leg,
    loc="lower center",
    ncol=4,
    fontsize=8,
    bbox_to_anchor=(0.5, -0.06),
)
fig2.tight_layout(rect=[0, 0.08, 1, 1])
st.pyplot(fig2)
plt.close(fig2)

# ---------------------------------------------------------------------------
# Section 3: Full Results Table
# ---------------------------------------------------------------------------
st.header("Full Results Table")

col1, col2, col3 = st.columns(3)
with col1:
    sel_detector = st.multiselect(
        "Detector",
        ["nli", "hallucinot"],
        default=["nli", "hallucinot"],
        format_func=lambda x: "NLI" if x == "nli" else "HalluciNot",
    )
with col2:
    sel_retriever = st.multiselect(
        "Retriever",
        ["gold", "dense"],
        default=["gold", "dense"],
    )
with col3:
    sel_strategy = st.multiselect(
        "Strategy",
        STRATEGIES,
        default=STRATEGIES,
        format_func=lambda x: STRATEGY_LABELS[x],
    )

display = df[
    df["detector"].isin(sel_detector)
    & df["retriever"].isin(sel_retriever)
    & df["corruption"].isin(sel_strategy)
].copy()

display["corruption"] = display["corruption"].map(STRATEGY_LABELS)
display["detector"] = display["detector"].map(
    {"nli": "NLI", "hallucinot": "HalluciNot"}
)
display = display.rename(
    columns={
        "detector": "Detector",
        "retriever": "Retriever",
        "corruption": "Strategy",
        "level": "Level",
        "accuracy": "Acc",
        "f1": "F1",
        "auroc": "AUROC",
        "auprc": "AUPRC",
        "ece": "ECE",
        "brier": "Brier",
        "n_samples": "N",
    }
)
display = display.sort_values(["Detector", "Retriever", "Strategy", "Level"])

st.dataframe(
    display.style.format(
        {
            "Acc": "{:.3f}",
            "F1": "{:.3f}",
            "AUROC": "{:.3f}",
            "AUPRC": "{:.3f}",
            "ECE": "{:.3f}",
            "Brier": "{:.3f}",
            "Level": "{:.2f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
