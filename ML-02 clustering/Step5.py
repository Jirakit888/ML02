# Step5.py
# Step 5: Fine-tune K-Means parameters for daily household electricity clustering
# Input : results/power_features.csv
# Output: results/tuning_kmeans.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

IN_DIR = "results"
OUT_DIR = "results"
IN_FILE = "power_features.csv"
OUT_FILE = "tuning_kmeans.csv"
RANDOM_STATE = 42


def load_scaled_features():
    df = pd.read_csv(os.path.join(IN_DIR, IN_FILE))
    feature_cols = [c for c in df.columns if c != "date" and not c.startswith("scaled_")]
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])
    return X, feature_cols


def tune_parameters(X):
    records = []
    for k in [2, 3, 4, 5, 6]:
        for n_init in [10, 20, 30]:
            for init_method in ["k-means++", "random"]:
                model = KMeans(
                    n_clusters=k,
                    n_init=n_init,
                    init=init_method,
                    random_state=RANDOM_STATE,
                )
                labels = model.fit_predict(X)
                records.append(
                    {
                        "k": k,
                        "n_init": n_init,
                        "init": init_method,
                        "inertia": round(float(model.inertia_), 2),
                        "silhouette": round(float(silhouette_score(X, labels)), 4),
                        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
                        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
                    }
                )
    tuning_df = pd.DataFrame(records).sort_values(
        by=["silhouette", "davies_bouldin"], ascending=[False, True]
    )
    return tuning_df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    X, feature_cols = load_scaled_features()
    print("Tuning K-Means on", len(feature_cols), "features...")

    tuning_df = tune_parameters(X)
    out_path = os.path.join(OUT_DIR, OUT_FILE)
    tuning_df.to_csv(out_path, index=False)

    print("\n=== Top 5 Parameter Combinations ===")
    print(tuning_df.head(5).to_string(index=False))
    print("\nSaved ->", out_path)