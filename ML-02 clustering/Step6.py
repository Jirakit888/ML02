# plot_result.py
# Step 6: Read every .csv result and plot the figures for electricity clustering
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"

CLUSTER_NAMES = {
    0: "Cluster 0",
    1: "Cluster 1",
    2: "Cluster 2",
    3: "Cluster 3",
}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_daily_power_trend():
    raw = pd.read_csv(os.path.join(OUT_DIR, "power_raw.csv"), low_memory=False)
    raw["Global_active_power"] = pd.to_numeric(raw["Global_active_power"], errors="coerce")
    raw["dt"] = pd.to_datetime(
        raw["Date"].astype(str) + " " + raw["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    raw = raw.dropna(subset=["dt", "Global_active_power"])
    daily = raw.set_index("dt")["Global_active_power"].resample("D").mean().dropna()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily.index, daily.values, color=COLORS[0], linewidth=0.8)
    ax.set_title("Daily average Global Active Power (kW)")
    ax.set_xlabel("Date")
    ax.set_ylabel("kW")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_daily_power_trend.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "power_features.csv"))
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    merged = feat.merge(res[["date", "cluster_k3"]], on="date", how="inner")

    show = ["mean", "max", "std", "avg_voltage", "sub3_mean", "day_night_ratio"]
    clusters = sorted(merged["cluster_k3"].unique())
    labels = [str(c) for c in clusters]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [merged[merged["cluster_k3"] == c][col].dropna() for c in clusters]
        axes[i].boxplot(data, tick_labels=labels)
        axes[i].set_title(col)
        axes[i].set_xlabel("Cluster (k=3)")
    plt.suptitle("Feature distribution by cluster (k=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # left: k = 3
    for i, c in enumerate(sorted(res["cluster_k3"].unique())):
        sub = res[res["cluster_k3"] == c]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[i], alpha=0.7, label="Cluster " + str(c))
    axes[0].set_title("K-Means result (k=3)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    # right: k = 4
    for i, c in enumerate(sorted(res["cluster_k4"].unique())):
        sub = res[res["cluster_k4"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[i], alpha=0.7, label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=4)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("Day type")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "davies_bouldin"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, m in enumerate(metrics):
        axes[i].bar(ev["model"], ev[m], color=COLORS[: len(ev)])
        axes[i].set_title(m)
        axes[i].tick_params(axis="x", rotation=15)
        for idx, v in enumerate(ev[m]):
            axes[i].text(idx, v, str(round(float(v), 4)), ha="center", va="bottom", fontsize=8)
    plt.suptitle("Clustering evaluation metrics")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_summary():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_kmeans.csv"))
    by_k = t.groupby("k")[["silhouette", "davies_bouldin"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(by_k["k"], by_k["silhouette"], "o-", color="tab:blue")
    axes[0].set_title("Mean Silhouette by k (higher better)")
    axes[0].set_xlabel("k")

    axes[1].plot(by_k["k"], by_k["davies_bouldin"], "s--", color="tab:red")
    axes[1].set_title("Mean Davies-Bouldin by k (lower better)")
    axes[1].set_xlabel("k")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_tuning_by_k.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_daily_power_trend()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    if os.path.exists(os.path.join(OUT_DIR, "crosstab_k3.csv")):
        plot_crosstab("crosstab_k3.csv", "Day type vs Cluster (k=3)", "5_crosstab_k3.png")
    if os.path.exists(os.path.join(OUT_DIR, "crosstab_k4.csv")):
        plot_crosstab("crosstab_k4.csv", "Day type vs Cluster (k=4)", "6_crosstab_k4.png")
    if os.path.exists(os.path.join(OUT_DIR, "evaluation.csv")):
        plot_evaluation()
    if os.path.exists(os.path.join(OUT_DIR, "tuning_kmeans.csv")):
        plot_tuning_summary()

    print("Saved all figures in folder:", FIG_DIR)