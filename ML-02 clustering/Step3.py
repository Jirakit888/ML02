# k_mean.py
# Step 3: K-Means clustering for daily household electricity usage
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette for k = 2..8 to choose k
#   3.3 Train K-Means with k = 3 (main daily usage patterns) and k = 4 (comparison)
#   3.4 Reduce to 2D with PCA (only for plotting)
# Input : results/power_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
IN_FILE = "power_features.csv"
K_MAIN = 3
K_ALT = 4
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, IN_FILE))
    # use unscaled base feature columns so we can standardize cleanly here
    feature_cols = [c for c in df.columns if c != "date" and not c.startswith("scaled_")]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=8):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features:", feature_cols)

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # K-Means with main k (k = 3)
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km_main = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_main = km_main.fit_predict(X)

    # K-Means with alternative k (k = 4)
    print("--- Train K-Means k =", K_ALT, "---")
    km_alt = KMeans(n_clusters=K_ALT, n_init=10, random_state=RANDOM_STATE)
    cluster_alt = km_alt.fit_predict(X)

    # PCA 2D for plotting
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    # save cluster result
    result = pd.concat([df[["date"]].reset_index(drop=True), df[feature_cols].reset_index(drop=True)], axis=1)
    result["cluster_k3"] = cluster_main
    result["cluster_k4"] = cluster_alt
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # save cluster centers (back to original scale)
    centers = scaler.inverse_transform(km_main.cluster_centers_)
    centers = pd.DataFrame(centers, columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (k=" + str(K_MAIN) + "):")
    print(result["cluster_k3"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")