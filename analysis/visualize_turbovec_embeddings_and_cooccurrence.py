"""
visualise_embeddings_tv.py
──────────────────────────
Classwise t-SNE / UMAP visualisation of the turbovec training embeddings.

Produces 4 plots:
  1. Task 1 — t-SNE coloured by risk level (Indicator / Ideation / Behavior / Attempt)
  2. Task 2 — t-SNE coloured by primary factor (most commonly cited factor per post)
  3. Task 2 — Factor co-occurrence heatmap (how often each pair of factors appears together)
  4. Task 1+2 — Side-by-side comparison panel saved as a single wide PNG

Requirements
------------
  pip install matplotlib seaborn scikit-learn pandas numpy

Inputs (produced by build_vector_db_turbovec.py)
-------
  train_embeddings_raw.npy
  train_labels.json
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.manifold import TSNE
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Paths ────────────────────────────────────────────────────────────────────
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "data", "train_embeddings_raw.npy")
LABELS_FILE     = os.path.join(BASE_DIR, "data", "train_labels.json")
ASSETS_DIR      = os.path.join(BASE_DIR, "assets")

# ── Canonical labels ──────────────────────────────────────────────────────────
RISK_LABELS = ["Indicator", "Ideation", "Behavior", "Attempt"]
FACTOR_LABELS = [
    "mental health issues", "physical health/characteristic", "substance use",
    "hopelessness", "emotion dysregulation", "low self-esteem",
    "poor school performance", "low socio-economic status", "interpersonal violence",
    "prior self-harm or suicidal thought/attempt", "poor social support",
    "interpersonal difficulty", "dysfunctional family", "exposure to others' suicide",
    "stressful life event", "traumatic experience", "cognitive deficits",
    "suicide means (with access)", "sexual orientation related issues",
    "social support", "coping strategy", "psychological capital",
    "sense of responsibility", "meaning in life",
]

# Short display names for the factor heatmap (keep plots readable)
FACTOR_SHORT = {
    "mental health issues":                       "mental health",
    "physical health/characteristic":              "physical health",
    "substance use":                               "substance use",
    "hopelessness":                                "hopelessness",
    "emotion dysregulation":                       "emotion dysreg.",
    "low self-esteem":                             "low self-esteem",
    "poor school performance":                     "school perf.",
    "low socio-economic status":                   "low SES",
    "interpersonal violence":                      "interp. violence",
    "prior self-harm or suicidal thought/attempt": "prior self-harm",
    "poor social support":                         "poor soc. support",
    "interpersonal difficulty":                    "interp. difficulty",
    "dysfunctional family":                        "dysfunc. family",
    "exposure to others' suicide":                 "exposure",
    "stressful life event":                        "stressful event",
    "traumatic experience":                        "trauma",
    "cognitive deficits":                          "cog. deficits",
    "suicide means (with access)":                 "means access",
    "sexual orientation related issues":           "LGBTQ+ issues",
    "social support":                              "social support",
    "coping strategy":                             "coping",
    "psychological capital":                       "psych. capital",
    "sense of responsibility":                     "responsibility",
    "meaning in life":                             "meaning in life",
}

# ── Colour palettes ───────────────────────────────────────────────────────────
RISK_COLOURS = {
    "Indicator": "#4CAF50",
    "Ideation":  "#FF9800",
    "Behavior":  "#F44336",
    "Attempt":   "#9C27B0",
}

# Viridis-style palette for factors (24 distinct colours)
FACTOR_COLOURS = sns.color_palette("tab20", 20) + sns.color_palette("Set3", 4)
FACTOR_COLOUR_MAP = {f: FACTOR_COLOURS[i] for i, f in enumerate(FACTOR_LABELS)}
NO_FACTOR_COLOUR  = "#CCCCCC"


# ── Helpers ───────────────────────────────────────────────────────────────────
def run_tsne(embeddings: np.ndarray, perplexity: int = 40, seed: int = 42) -> np.ndarray:
    print(f"Running t-SNE on {len(embeddings)} vectors (perplexity={perplexity}) ...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed,
                max_iter=1000, verbose=1)
    return tsne.fit_transform(embeddings)


def get_primary_factor(factor_list: list) -> str:
    """Return the first canonical factor in the list, or None."""
    valid = set(FACTOR_LABELS)
    for f in factor_list:
        if f in valid:
            return f
    return None


# ── Plot 1 — Task 1: Risk level ───────────────────────────────────────────────
def plot_task1(ax, coords: np.ndarray, risk_labels: list):
    ax.set_facecolor("#0F1117")
    for risk in RISK_LABELS:
        mask = [r == risk for r in risk_labels]
        x = coords[mask, 0]
        y = coords[mask, 1]
        ax.scatter(x, y, s=14, alpha=0.75, linewidths=0,
                   color=RISK_COLOURS[risk], label=f"{risk} (n={mask.count(True)})",
                   rasterized=True)

    ax.set_title("Task 1 — Risk Level", fontsize=15, fontweight="bold",
                 color="white", pad=12)
    ax.set_xlabel("t-SNE dim 1", color="white")
    ax.set_ylabel("t-SNE dim 2", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    legend = ax.legend(framealpha=0.25, facecolor="#1E1E2E", edgecolor="#555",
                       labelcolor="white", fontsize=9, markerscale=1.5)
    return ax


# ── Plot 2 — Task 2: Primary factor ──────────────────────────────────────────
def plot_task2_primary(ax, coords: np.ndarray, factor_lists: list):
    primary = [get_primary_factor(fl) for fl in factor_lists]

    # Count and determine top-N factors to show (rest go to "other")
    counts  = Counter(p for p in primary if p is not None)
    top_factors = [f for f, _ in counts.most_common(15)]

    ax.set_facecolor("#0F1117")

    # Plot "no factor" / "other" first (background)
    for label, colour in [("no factor", NO_FACTOR_COLOUR)]:
        mask = np.array([p is None for p in primary])
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       s=8, alpha=0.3, linewidths=0, color=colour,
                       label=f"none (n={mask.sum()})", rasterized=True)

    # Plot remaining factors (low-count ones in a neutral grey)
    for factor in FACTOR_LABELS:
        mask = np.array([p == factor for p in primary])
        if not mask.any():
            continue
        colour = FACTOR_COLOUR_MAP[factor] if factor in top_factors else "#888888"
        short  = FACTOR_SHORT.get(factor, factor)
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=14, alpha=0.8, linewidths=0, color=colour,
                   label=f"{short} (n={mask.sum()})" if factor in top_factors else "_nolegend_",
                   rasterized=True)

    ax.set_title("Task 2 — Primary Factor", fontsize=15, fontweight="bold",
                 color="white", pad=12)
    ax.set_xlabel("t-SNE dim 1", color="white")
    ax.set_ylabel("t-SNE dim 2", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.legend(framealpha=0.25, facecolor="#1E1E2E", edgecolor="#555",
               labelcolor="white", fontsize=7.5, markerscale=1.5,
               ncol=2, loc="upper left")
    return ax


# ── Plot 3 — Factor co-occurrence heatmap ────────────────────────────────────
def plot_cooccurrence(ax, factor_lists: list):
    n = len(FACTOR_LABELS)
    matrix = np.zeros((n, n), dtype=int)

    for fl in factor_lists:
        present = [f for f in set(fl) if f in set(FACTOR_LABELS)]
        indices = [FACTOR_LABELS.index(f) for f in present]
        for i in indices:
            for j in indices:
                matrix[i, j] += 1

    short_labels = [FACTOR_SHORT[f] for f in FACTOR_LABELS]
    df_heatmap   = pd.DataFrame(matrix, index=short_labels, columns=short_labels)

    # Only show non-zero rows/columns
    nonzero = df_heatmap.sum(axis=1) > 0
    df_heatmap = df_heatmap.loc[nonzero, nonzero]

    sns.heatmap(
        df_heatmap, ax=ax,
        cmap="magma", linewidths=0.3, linecolor="#1E1E2E",
        annot=True, fmt="d", annot_kws={"size": 6},
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title("Task 2 — Factor Co-occurrence\n(diagonal = single-factor count)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0,  labelsize=7)
    return ax


# ── Plot 4 — Risk-coloured scatter with factor size ──────────────────────────
def plot_risk_x_factors(ax, coords: np.ndarray, risk_labels: list, factor_lists: list):
    """Scatter where colour = risk level, point size = number of factors."""
    ax.set_facecolor("#0F1117")
    for risk in RISK_LABELS:
        mask = np.array([r == risk for r in risk_labels])
        sizes = np.array([max(1, len(fl)) for fl in factor_lists])
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=sizes[mask] * 6 + 6, alpha=0.65, linewidths=0,
                   color=RISK_COLOURS[risk],
                   label=risk, rasterized=True)

    ax.set_title("Task 1 + 2 — Risk (colour) × Factor count (size)",
                 fontsize=13, fontweight="bold", color="white", pad=12)
    ax.set_xlabel("t-SNE dim 1", color="white")
    ax.set_ylabel("t-SNE dim 2", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    # Risk legend
    risk_patches = [mpatches.Patch(color=RISK_COLOURS[r], label=r) for r in RISK_LABELS]
    ax.legend(handles=risk_patches, framealpha=0.25, facecolor="#1E1E2E",
               edgecolor="#555", labelcolor="white", fontsize=9)
    # Size legend
    for n_factors in [1, 3, 6]:
        ax.scatter([], [], s=n_factors * 6 + 6, c="white", alpha=0.6,
                   label=f"{n_factors} factor{'s' if n_factors > 1 else ''}")
    ax.legend(handles=risk_patches +
              [mpatches.Patch(color="none", label="")] +
              [plt.scatter([], [], s=n * 6 + 6, c="white", alpha=0.6)
               for n in [1, 3, 6]],
              framealpha=0.25, facecolor="#1E1E2E", edgecolor="#555",
              labelcolor="white", fontsize=8)
    return ax


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Loading embeddings from {EMBEDDINGS_FILE} ...")
    embeddings = np.load(EMBEDDINGS_FILE)

    print(f"Loading labels from {LABELS_FILE} ...")
    with open(LABELS_FILE) as f:
        labels = json.load(f)

    risk_labels  = labels["risk_labels"]
    factor_lists = labels["factor_lists"]

    print(f"  {len(embeddings)} vectors, {embeddings.shape[1]} dims")
    print("  Risk distribution:", Counter(risk_labels))

    # t-SNE (shared across all plots)
    coords = run_tsne(embeddings, perplexity=40)

    # ── Figure 1: Task 1 + Task 2 side-by-side ──────────────────────────────
    print("\nRendering classwise scatter plots ...")
    fig1, axes1 = plt.subplots(1, 2, figsize=(20, 9))
    fig1.patch.set_facecolor("#0F1117")
    plot_task1(axes1[0], coords, risk_labels)
    plot_task2_primary(axes1[1], coords, factor_lists)
    fig1.suptitle("Embedding Space Analysis — Training Set",
                  fontsize=18, fontweight="bold", color="white", y=1.01)
    plt.tight_layout()
    os.makedirs(ASSETS_DIR, exist_ok=True)
    fig1.savefig(os.path.join(ASSETS_DIR, "embeddings_scatter.png"), dpi=150, bbox_inches="tight",
                 facecolor=fig1.get_facecolor())
    print("  Saved: assets/embeddings_scatter.png")
    plt.show()

    # ── Figure 2: Factor co-occurrence heatmap ───────────────────────────────
    print("\nRendering factor co-occurrence heatmap ...")
    fig2, ax2 = plt.subplots(figsize=(16, 13))
    fig2.patch.set_facecolor("white")
    plot_cooccurrence(ax2, factor_lists)
    plt.tight_layout()
    fig2.savefig(os.path.join(ASSETS_DIR, "factor_cooccurrence.png"), dpi=150, bbox_inches="tight")
    print("  Saved: assets/factor_cooccurrence.png")
    plt.show()

    # ── Figure 3: Risk × Factor count combined ──────────────────────────────
    print("\nRendering combined risk x factor scatter ...")
    fig3, ax3 = plt.subplots(figsize=(11, 9))
    fig3.patch.set_facecolor("#0F1117")
    plot_risk_x_factors(ax3, coords, risk_labels, factor_lists)
    plt.tight_layout()
    fig3.savefig(os.path.join(ASSETS_DIR, "embeddings_risk_x_factors.png"), dpi=150, bbox_inches="tight",
                 facecolor=fig3.get_facecolor())
    print("  Saved: assets/embeddings_risk_x_factors.png")
    plt.show()

    print("\nAll plots saved.")


if __name__ == "__main__":
    main()
