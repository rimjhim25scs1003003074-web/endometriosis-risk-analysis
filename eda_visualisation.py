"""
eda_visualisation.py
--------------------
Performs complete Exploratory Data Analysis on the endometriosis dataset.
Produces all figures described in the project report:
  Figure 3.1 – Class Distribution Pie Chart
  Figure 3.2 – Feature Correlation Heatmap
  Figure 3.3 – Data Preprocessing Flow (text diagram, saved as PNG)
  Figure 4.3 – Feature Importance (after model training, called from main.py)
  + Extra EDA charts: boxplots, histograms, pairplot subset
"""

import os
import warnings

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Output folder ──────────────────────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)

RISK_PALETTE = {0: "#4CAF50", 1: "#FF9800", 2: "#F44336"}
RISK_LABELS  = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
RISK_COLORS  = ["#4CAF50", "#FF9800", "#F44336"]


def load_data(path="endometriosis_dataset.csv"):
    df = pd.read_csv(path)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3.1  Class Distribution Pie Chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_class_distribution(df):
    counts = df["Endometriosis_Risk"].value_counts().sort_index()
    labels = [RISK_LABELS[i] for i in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Figure 3.1: Class Distribution of Endometriosis Risk",
                 fontsize=14, fontweight="bold", y=1.01)

    # Pie
    wedges, texts, autotexts = axes[0].pie(
        counts, labels=labels, colors=RISK_COLORS,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 11}
    )
    for at in autotexts:
        at.set_fontweight("bold")
    axes[0].set_title("Proportion of Each Risk Class", fontsize=12)

    # Bar
    bars = axes[1].bar(labels, counts.values, color=RISK_COLORS,
                       edgecolor="white", linewidth=0.8, width=0.5)
    for bar, val in zip(bars, counts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 6, str(val),
                     ha="center", va="bottom", fontweight="bold", fontsize=11)
    axes[1].set_ylabel("Number of Patients", fontsize=11)
    axes[1].set_title("Count of Each Risk Class", fontsize=12)
    axes[1].set_ylim(0, max(counts.values) * 1.15)
    axes[1].tick_params(axis="x", labelsize=10)
    sns.despine(ax=axes[1])

    plt.tight_layout()
    plt.savefig("figures/fig3_1_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/fig3_1_class_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3.2  Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
def plot_correlation_heatmap(df):
    # Encode categoricals for correlation
    df_enc = df.copy()
    df_enc["Menstrual_Regularity"] = (df_enc["Menstrual_Regularity"] == "Irregular").astype(int)
    df_enc["Flow_Heaviness"]       = df_enc["Flow_Heaviness"].map({"Light": 0, "Moderate": 1, "Heavy": 2})
    df_enc["Physical_Activity"]    = df_enc["Physical_Activity"].map({"Low": 0, "Moderate": 1, "High": 2})
    df_enc.drop(columns=["Pain_Location"], inplace=True)

    num_df = df_enc.select_dtypes(include=[np.number])
    corr   = num_df.corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, linewidths=0.5,
                linecolor="white", annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Figure 3.2: Feature Correlation Heatmap",
                 fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("figures/fig3_2_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/fig3_2_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3.3  Preprocessing Pipeline (visual flow diagram)
# ══════════════════════════════════════════════════════════════════════════════
def plot_preprocessing_pipeline():
    steps = [
        "Raw Dataset\n(1000 records)",
        "Check for\nMissing Values",
        "Remove\nDuplicates",
        "Outlier\nDetection & Capping",
        "Feature\nEngineering",
        "Label & One-Hot\nEncoding",
        "Standard\nScaling",
        "Train-Test Split\n(80% / 20%)",
        "Model-Ready\nDataset",
    ]
    colors = ["#1976D2", "#42A5F5", "#42A5F5", "#42A5F5",
              "#66BB6A", "#66BB6A", "#66BB6A", "#FF7043", "#388E3C"]

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis("off")
    ax.set_title("Figure 3.3: Data Preprocessing Pipeline",
                 fontsize=13, fontweight="bold", pad=8)

    n = len(steps)
    box_w, box_h = 0.10, 0.50
    gap = (1.0 - n * box_w) / (n + 1)

    for i, (step, color) in enumerate(zip(steps, colors)):
        x = gap * (i + 1) + box_w * i
        fancy = mpatches.FancyBboxPatch(
            (x, 0.25), box_w, box_h,
            boxstyle="round,pad=0.01",
            facecolor=color, edgecolor="white", linewidth=1.2, zorder=2
        )
        ax.add_patch(fancy)
        ax.text(x + box_w / 2, 0.50, step, ha="center", va="center",
                fontsize=7.5, color="white", fontweight="bold", zorder=3,
                multialignment="center")
        if i < n - 1:
            arrow_x = x + box_w + 0.003
            ax.annotate("", xy=(arrow_x + gap - 0.003, 0.50),
                        xytext=(arrow_x, 0.50),
                        arrowprops=dict(arrowstyle="->", color="#455A64", lw=1.5),
                        zorder=4)

    plt.tight_layout()
    plt.savefig("figures/fig3_3_preprocessing_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/fig3_3_preprocessing_pipeline.png")


# ══════════════════════════════════════════════════════════════════════════════
# Extra EDA  Boxplots of key clinical features by risk class
# ══════════════════════════════════════════════════════════════════════════════
def plot_clinical_boxplots(df):
    features = ["Pelvic_Pain_Score", "BMI", "Age", "Stress_Level",
                "Cycle_Duration_days", "Age_at_Menarche"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("EDA: Key Clinical Features by Endometriosis Risk Level",
                 fontsize=14, fontweight="bold")

    df_plot = df.copy()
    df_plot["Risk_Label"] = df_plot["Endometriosis_Risk"].map(RISK_LABELS)
    order = ["Low Risk", "Moderate Risk", "High Risk"]

    for ax, feat in zip(axes.flat, features):
        sns.boxplot(data=df_plot, x="Risk_Label", y=feat,
                    order=order, palette=RISK_COLORS, width=0.5,
                    linewidth=1.2, fliersize=3, ax=ax)
        ax.set_title(feat.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(feat.replace("_", " "), fontsize=9)
        ax.tick_params(axis="x", labelsize=9)
        sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig("figures/eda_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/eda_boxplots.png")


# ══════════════════════════════════════════════════════════════════════════════
# Extra EDA  Categorical features vs Risk
# ══════════════════════════════════════════════════════════════════════════════
def plot_categorical_bars(df):
    cat_cols = ["Menstrual_Regularity", "Flow_Heaviness",
                "Physical_Activity", "Smoking", "Family_History"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    fig.suptitle("EDA: Categorical Features vs Endometriosis Risk Level",
                 fontsize=13, fontweight="bold")

    df_plot = df.copy()
    df_plot["Risk_Label"] = df_plot["Endometriosis_Risk"].map(RISK_LABELS)
    order = ["Low Risk", "Moderate Risk", "High Risk"]

    for ax, col in zip(axes, cat_cols):
        ct = pd.crosstab(df_plot[col], df_plot["Risk_Label"])
        ct = ct.reindex(columns=order, fill_value=0)
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
        ct_pct.plot(kind="bar", ax=ax, color=RISK_COLORS,
                    edgecolor="white", linewidth=0.6, width=0.7)
        ax.set_title(col.replace("_", " "), fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("% of Patients", fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.legend(fontsize=7)
        sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig("figures/eda_categorical_bars.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/eda_categorical_bars.png")


# ══════════════════════════════════════════════════════════════════════════════
# Extra EDA  Pain score distribution histogram
# ══════════════════════════════════════════════════════════════════════════════
def plot_pain_score_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    df_plot = df.copy()
    df_plot["Risk_Label"] = df_plot["Endometriosis_Risk"].map(RISK_LABELS)

    for label, color in zip(["Low Risk", "Moderate Risk", "High Risk"], RISK_COLORS):
        subset = df_plot[df_plot["Risk_Label"] == label]["Pelvic_Pain_Score"]
        ax.hist(subset, bins=15, alpha=0.65, color=color,
                label=label, edgecolor="white")

    ax.set_xlabel("Pelvic Pain Score (0–10)", fontsize=12)
    ax.set_ylabel("Number of Patients", fontsize=12)
    ax.set_title("Pelvic Pain Score Distribution by Risk Level", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig("figures/eda_pain_score_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: figures/eda_pain_score_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Run all EDA
# ══════════════════════════════════════════════════════════════════════════════
def run_all_eda(df=None):
    if df is None:
        df = load_data()
    print("\n[ EDA & Visualisation ]")
    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_preprocessing_pipeline()
    plot_clinical_boxplots(df)
    plot_categorical_bars(df)
    plot_pain_score_distribution(df)
    print("  All EDA figures saved to ./figures/\n")


if __name__ == "__main__":
    run_all_eda()
