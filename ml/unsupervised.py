import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

os.makedirs("saved_models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# 1. Load preprocessed splits & feature names
X_train, X_test, y_train, y_test = joblib.load("data/processed/splits.pkl")
prep_data = joblib.load("saved_models/preprocessor.pkl")
feature_names = prep_data["feature_names"]

# 2. K-Means Clustering (fit on training data only)
print("Running K-Means Clustering...")
best_k = 2
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
train_clusters = kmeans.fit_predict(X_train)
test_clusters = kmeans.predict(X_test)

sil_score = silhouette_score(X_train, train_clusters)
print(f"K-Means (k={best_k}) Silhouette Score: {sil_score:.4f}")

# Compare discovered clusters with actual is_fake labels
cluster_df = pd.DataFrame({"cluster": train_clusters, "is_fake": y_train})
print("\nCluster vs Actual Label Breakdown (Training Set):")
print(pd.crosstab(cluster_df["cluster"], cluster_df["is_fake"], margins=True))

# 3. Isolation Forest Anomaly Detection
print("\nRunning Isolation Forest...")
iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42
)
iso_forest.fit(X_train)
test_anomalies = iso_forest.predict(X_test)  # -1 = anomaly, 1 = normal
n_anomalies = int(np.sum(test_anomalies == -1))
print(f"Isolation Forest flagged {n_anomalies}/{len(X_test)} ({n_anomalies/len(X_test)*100:.1f}%) test accounts as anomalous.")

# 4. PCA 2D Projection for Visualizations & Factor Analysis
pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train)
explained_var = pca.explained_variance_ratio_.sum() * 100
print(f"\nPCA 2D captures {explained_var:.2f}% of total variance.")

# Top influencing features on Principal Component 1 & 2
loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2"],
    index=feature_names
)
loadings["abs_PC1"] = loadings["PC1"].abs()
print("\nTop 8 Influencing Factors (PCA PC1 Loadings):")
print(loadings.sort_values("abs_PC1", ascending=False)[["PC1", "PC2"]].head(8))

# Plot 1: PCA Colored by K-Means Cluster
plt.figure(figsize=(8, 6), dpi=300)
sns.scatterplot(
    x=X_train_pca[:, 0], y=X_train_pca[:, 1],
    hue=train_clusters, palette="viridis", alpha=0.7, s=35
)
plt.title(f"K-Means Clusters in 2D PCA Space (k={best_k})")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend(title="Cluster")
plt.tight_layout()
plt.savefig("static/plots/pca_clusters.png")
plt.close()

# Plot 2: PCA Colored by Actual Label (Real vs Fake)
label_map = {0: "Real (0)", 1: "Fake (1)"}
y_labels = [label_map[val] for val in y_train]

plt.figure(figsize=(8, 6), dpi=300)
sns.scatterplot(
    x=X_train_pca[:, 0], y=X_train_pca[:, 1],
    hue=y_labels, palette={"Real (0)": "#2ecc71", "Fake (1)": "#e74c3c"},
    alpha=0.7, s=35
)
plt.title("Actual Real vs. Fake Accounts in 2D PCA Space")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend(title="Ground Truth")
plt.tight_layout()
plt.savefig("static/plots/pca_real_vs_fake.png")
plt.close()

# 5. Save unsupervised models
joblib.dump(kmeans, "saved_models/kmeans.pkl")
joblib.dump(iso_forest, "saved_models/isolation_forest.pkl")
joblib.dump(pca, "saved_models/pca.pkl")

print("\nSaved kmeans.pkl, isolation_forest.pkl, pca.pkl and PCA plots successfully!")