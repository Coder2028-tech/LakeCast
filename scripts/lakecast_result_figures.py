import json

import matplotlib.pyplot as plt
import numpy as np

TEAL, RUST, GREY = "#2a7f7a", "#b4531f", "#8a8a8a"
REPCOL = {"raw": TEAL, "log": "#7bb2ad", "anomaly": "#b9d6d3"}
plt.rcParams.update(
    {"figure.dpi": 150, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)


def architecture_figure():
    bf = json.load(open("results/base_factorial.json"))
    archs = ["rf", "lstm", "gru"]
    reps = ["raw", "log", "anomaly"]
    labels = {"rf": "Random\nForest", "lstm": "LSTM", "gru": "GRU"}
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(3)
    w = 0.26
    for i, rep in enumerate(reps):
        ax.bar(
            x + (i - 1) * w,
            [bf[f"{a}_{rep}"]["mean"] for a in archs],
            w,
            label=rep,
            color=REPCOL[rep],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([labels[a] for a in archs])
    ax.set_ylim(0, 50)
    ax.set_ylabel("Test RMSE (ug/L)")
    ax.set_title("Architecture drives skill; representation barely matters (lower = better)")
    ax.legend(frameon=False, title="representation", loc="upper right")
    ax.text(
        0.015,
        0.9,
        "Architecture eta^2 = 0.45 (p < 0.001)\nRepresentation eta^2 = 0.03 (n.s.)",
        transform=ax.transAxes,
        fontsize=10,
        color="#444",
        va="top",
    )
    fig.tight_layout()
    fig.savefig("results/architecture_dominance.png", bbox_inches="tight")
    print("saved results/architecture_dominance.png")


def baselines_figure():
    hy = json.load(open("results/hybrid_results.json"))
    persistence = json.load(open("results/matched_gru.json"))["persistence"]["rmse"][0]
    meth = ["Persistence", "Per-lake\nmedian", "LSTM", "GRU", "Blend"]
    val = [
        persistence,
        hy["baseline(per-lake median)"]["rmse"][0],
        hy["lstm_direct"]["rmse"][0],
        hy["gru_direct"]["rmse"][0],
        hy["gru_blend"]["rmse"][0],
    ]
    col = [GREY, GREY, TEAL, TEAL, RUST]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(np.arange(5), val, color=col, edgecolor="white", linewidth=0.5, width=0.68)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(meth)
    ax.set_ylim(0, 44)
    ax.set_ylabel("Test RMSE (ug/L)")
    ax.set_title("Models beat naive baselines on the same held-out lakes (lower = better)")
    for i, v in enumerate(val):
        ax.text(i, v + 0.7, f"{v:.1f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/models_vs_baselines.png", bbox_inches="tight")
    print("saved results/models_vs_baselines.png")


if __name__ == "__main__":
    architecture_figure()
    baselines_figure()
