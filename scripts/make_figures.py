"""Generate every figure in the ConfTM paper from results JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "paper" / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def fig_coverage():
    data = load("coverage.json")
    s = data["summary"]
    alphas = sorted({float(k.split("/")[0].split("=")[1]) for k in s.keys()})
    methods = ["split/negative_softmax", "split/vote_deficit",
               "split/aps", "mondrian/negative_softmax"]
    nice = {"split/negative_softmax": "split, negative_softmax",
            "split/vote_deficit":     "split, vote_deficit",
            "split/aps":              "split, APS",
            "mondrian/negative_softmax": "Mondrian, negative_softmax"}

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    # Coverage vs alpha
    ax = axes[0]
    for m in methods:
        cov_means = []
        cov_stds = []
        for alpha in alphas:
            k = f"alpha={alpha:.2f}/{m}"
            cov_means.append(s[k]["coverage_mean"])
            cov_stds.append(s[k]["coverage_std"])
        ax.errorbar(alphas, cov_means, yerr=cov_stds, marker="o",
                    label=nice[m], capsize=3)
    ax.plot(alphas, [1 - a for a in alphas], color="black", linestyle="--",
            linewidth=1, label="target $1 - \\alpha$")
    ax.set_xlabel("Miscoverage level $\\alpha$")
    ax.set_ylabel("Empirical coverage")
    ax.set_xlim(0, 0.35); ax.set_ylim(0.6, 1.02)
    ax.set_title("Coverage holds across $\\alpha$")
    ax.legend(loc="lower left", fontsize=8)

    # Size vs alpha
    ax = axes[1]
    for m in methods:
        size_means = []
        size_stds = []
        for alpha in alphas:
            k = f"alpha={alpha:.2f}/{m}"
            size_means.append(s[k]["size_mean"])
            size_stds.append(s[k]["size_std"])
        ax.errorbar(alphas, size_means, yerr=size_stds, marker="s",
                    label=nice[m], capsize=3)
    ax.set_xlabel("Miscoverage level $\\alpha$")
    ax.set_ylabel("Mean prediction-set size")
    ax.set_xlim(0, 0.35)
    ax.set_title("Set size shrinks with looser coverage")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "coverage.png", dpi=200)
    fig.savefig(FIGS_DIR / "coverage.pdf")
    plt.close(fig)


def fig_efficiency():
    data = load("efficiency.json")
    s = data["summary"]
    methods = ["naive_cutoff", "split_neg_softmax", "split_vote_deficit",
               "mondrian_neg_softmax"]
    nice = {"naive_cutoff": "Naive\nsoftmax cutoff",
            "split_neg_softmax": "Split conformal\nnegative_softmax",
            "split_vote_deficit": "Split conformal\nvote_deficit",
            "mondrian_neg_softmax": "Mondrian\nconformal"}
    cov_means = [s[m]["coverage_mean"] for m in methods]
    cov_stds  = [s[m]["coverage_std"]  for m in methods]
    size_means = [s[m]["size_mean"] for m in methods]
    size_stds  = [s[m]["size_std"]  for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    x = np.arange(len(methods))
    colors = ["#cf6679", "#3a7caf", "#7caf3a", "#a07acf"]
    axes[0].bar(x, cov_means, yerr=cov_stds, capsize=4, color=colors)
    axes[0].axhline(0.9, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x); axes[0].set_xticklabels([nice[m] for m in methods],
                                                     fontsize=8)
    axes[0].set_ylim(0.85, 0.95)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_title("Coverage (target $1-\\alpha=0.9$)")
    for i, v in enumerate(cov_means):
        axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)

    axes[1].bar(x, size_means, yerr=size_stds, capsize=4, color=colors)
    axes[1].set_xticks(x); axes[1].set_xticklabels([nice[m] for m in methods],
                                                     fontsize=8)
    axes[1].set_ylabel("Mean prediction-set size")
    axes[1].set_title("Set size (lower is better)")
    for i, v in enumerate(size_means):
        axes[1].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "efficiency.png", dpi=200)
    fig.savefig(FIGS_DIR / "efficiency.pdf")
    plt.close(fig)


def fig_drift():
    data = load("drift.json")
    rows = data["per_seed"]
    # average the running coverage trajectories across seeds
    static_traces = [r["static_running_coverage"] for r in rows]
    aci_traces = [r["aci_running_coverage"] for r in rows]
    L = min(len(t) for t in static_traces)
    static = np.array([t[:L] for t in static_traces])
    aci = np.array([t[:L] for t in aci_traces])

    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    t = np.arange(L)
    static_mean = static.mean(axis=0)
    static_std = static.std(axis=0)
    aci_mean = aci.mean(axis=0)
    aci_std = aci.std(axis=0)
    ax.plot(t, static_mean, color="#cf6679", label="Static split conformal")
    ax.fill_between(t, static_mean - static_std, static_mean + static_std,
                    color="#cf6679", alpha=0.2)
    ax.plot(t, aci_mean, color="#3a7caf", label="Adaptive ConfTM (ACI)")
    ax.fill_between(t, aci_mean - aci_std, aci_mean + aci_std,
                    color="#3a7caf", alpha=0.2)
    ax.axhline(0.9, color="black", linestyle="--", linewidth=1,
               label="target $1 - \\alpha = 0.9$")
    ax.set_xlabel("Stream position (post-drift)")
    ax.set_ylabel("Running empirical coverage (200-step window)")
    ax.set_title("Under drift, static conformal loses coverage; "
                 "adaptive recovers")
    ax.legend(loc="lower right")
    ax.set_ylim(0.65, 1.0)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "drift.png", dpi=200)
    fig.savefig(FIGS_DIR / "drift.pdf")
    plt.close(fig)


def fig_cov_recourse():
    data = load("cov_recourse.json")
    s = data["summary"]
    alphas = sorted({float(k.split("/")[0].split("=")[1]) for k in s.keys()})
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    width = 0.35
    x = np.arange(len(alphas))
    naive_flip = [s[f"alpha={a:.2f}/naive_recourse"]["flip_rate_under_noise_mean"]
                  for a in alphas]
    naive_std  = [s[f"alpha={a:.2f}/naive_recourse"]["flip_rate_under_noise_std"]
                  for a in alphas]
    cov_flip = [s[f"alpha={a:.2f}/coverage_recourse"]["flip_rate_under_noise_mean"]
                for a in alphas]
    cov_std  = [s[f"alpha={a:.2f}/coverage_recourse"]["flip_rate_under_noise_std"]
                for a in alphas]
    ax.bar(x - width / 2, naive_flip, width=width, yerr=naive_std, capsize=3,
           label="Naive recourse", color="#cf6679")
    ax.bar(x + width / 2, cov_flip, width=width, yerr=cov_std, capsize=3,
           label="Coverage-guaranteed recourse", color="#3a7caf")
    ax.plot(x, [1 - a for a in alphas], color="black", linestyle="--",
            linewidth=1, label="target $1 - \\alpha$")
    ax.set_xticks(x); ax.set_xticklabels([f"$\\alpha = {a:.2f}$" for a in alphas])
    ax.set_ylabel("Flip rate under feature noise")
    ax.set_ylim(0, 1.05)
    ax.set_title("Recourse robustness under feature noise")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "cov_recourse.png", dpi=200)
    fig.savefig(FIGS_DIR / "cov_recourse.pdf")
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.axis("off")
    boxes = [
        ("Multi-class TM\n(base classifier)",       0.04, 0.55, 0.22, 0.20, "#fde2e1"),
        ("Calibration set\n$(X_c, y_c)$",            0.04, 0.20, 0.22, 0.20, "#cfe6f7"),
        ("Nonconformity scores\n(vote_deficit, neg_softmax, APS)",
                                                     0.32, 0.55, 0.24, 0.20, "#fff5cc"),
        ("Quantile $\\hat q$\nsplit / Mondrian / adaptive",
                                                     0.32, 0.20, 0.24, 0.20, "#dbf3d9"),
        ("Prediction set\n$\\hat C_\\alpha(x)$",     0.62, 0.55, 0.20, 0.20, "#e7d3ff"),
        ("Coverage-guaranteed\nrecourse",            0.62, 0.20, 0.20, 0.20, "#e7d3ff"),
    ]
    for txt, x, y, w, h, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=c, edgecolor="black",
                                   linewidth=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5)
    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", linewidth=1.0))
    arr(0.26, 0.65, 0.32, 0.65)
    arr(0.26, 0.30, 0.32, 0.30)
    arr(0.44, 0.55, 0.44, 0.40)
    arr(0.56, 0.65, 0.62, 0.65)
    arr(0.56, 0.30, 0.62, 0.30)
    arr(0.72, 0.55, 0.72, 0.40)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("ConfTM: Conformal Tsetlin Machine", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "architecture.png", dpi=200)
    fig.savefig(FIGS_DIR / "architecture.pdf")
    plt.close(fig)


def main():
    fig_coverage()
    fig_efficiency()
    fig_drift()
    fig_cov_recourse()
    fig_architecture()
    print(f"Wrote figures to {FIGS_DIR}")


if __name__ == "__main__":
    main()
