# evaluation.py
# Step 4: Evaluate clustering result for household electricity usage
#   Internal metrics (no ground-truth label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   Behavior comparison (compare clusters with day_type: weekday vs weekend):
#       - Cluster summary table (mean of features per cluster)
#       - Crosstab of day_type vs cluster_k3 and cluster_k4
# Input : results/power_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/cluster_summary.csv
#         results/crosstab_k3.csv
#         results/crosstab_k4.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

OUT_DIR = "results"


def get_day_type(date_series):
    dt = pd.to_datetime(date_series)
    return dt.dt.dayofweek.apply(lambda d: "weekend" if d >= 5 else "weekday")


def evaluate_internal(X, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
    }


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "power_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # use the same features as k_mean.py
    feature_cols = [c for c in features.columns if c != "date" and not c.startswith("scaled_")]
    X = StandardScaler().fit_transform(features[feature_cols])

    day_type = get_day_type(result["date"])

    scores = []
    scores.append(evaluate_internal(X, result["cluster_k3"], "KMeans k=3 (main)"))
    scores.append(evaluate_internal(X, result["cluster_k4"], "KMeans k=4 (compare)"))
    scores_df = pd.DataFrame(scores).round(4)
    scores_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    # mean behavior per cluster (k=3)
    summary_df = result.groupby("cluster_k3")[feature_cols].mean().round(4).reset_index()
    summary_df.insert(1, "days_count", result["cluster_k3"].value_counts().sort_index().values)
    summary_df.to_csv(os.path.join(OUT_DIR, "cluster_summary.csv"), index=False)

    # crosstab: day_type vs cluster
    ct3 = pd.crosstab(day_type, result["cluster_k3"], rownames=["day_type"], colnames=["cluster_k3"])
    ct4 = pd.crosstab(day_type, result["cluster_k4"], rownames=["day_type"], colnames=["cluster_k4"])
    ct3.to_csv(os.path.join(OUT_DIR, "crosstab_k3.csv"))
    ct4.to_csv(os.path.join(OUT_DIR, "crosstab_k4.csv"))

    print("\n=== Cluster Summary (k=3) ===")
    print(summary_df.to_string(index=False))
    print("\n=== Day Type vs Cluster (k=3) ===")
    print(ct3)
    print("\n=== Day Type vs Cluster (k=4) ===")
    print(ct4)
    print("\nSaved -> results/evaluation.csv, results/cluster_summary.csv, results/crosstab_k3.csv, results/crosstab_k4.csv")