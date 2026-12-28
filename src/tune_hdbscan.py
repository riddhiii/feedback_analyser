
import pandas as pd
import numpy as np
import hdbscan

from sklearn.metrics import silhouette_score

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/reviews_experimental.csv")

embeddings = np.load(
    "data/review_embeddings_experimental.npy"
)

# --------------------------------------------------
# 2. DEFINE EXPERIMENTS
# --------------------------------------------------

experiments = [
    {"min_cluster_size": 25, "min_samples": 5},
    {"min_cluster_size": 25, "min_samples": 3},
    {"min_cluster_size": 25, "min_samples": 2},
    {"min_cluster_size": 15, "min_samples": 3},
]

results = []

# --------------------------------------------------
# 3. RUN EACH EXPERIMENT
# --------------------------------------------------

for i, params in enumerate(experiments):

    print("\n" + "=" * 60)
    print(f"EXPERIMENT {i + 1}")
    print("=" * 60)

    print("Parameters:", params)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=params["min_cluster_size"],
        min_samples=params["min_samples"],
        metric="euclidean",
        cluster_selection_method="eom"
    )

    labels = clusterer.fit_predict(embeddings)

    # Count clusters excluding noise
    unique_labels = set(labels)

    number_of_clusters = len(unique_labels - {-1})

    # Count noise
    noise_count = np.sum(labels == -1)

    noise_percentage = (
        noise_count / len(labels)
    ) * 100

    # Calculate silhouette only for assigned reviews
    mask = labels != -1

    assigned_labels = labels[mask]
    assigned_embeddings = embeddings[mask]

    if len(np.unique(assigned_labels)) >= 2:

        score = silhouette_score(
            assigned_embeddings,
            assigned_labels,
            sample_size=min(1000, len(assigned_labels)),
            random_state=42
        )

    else:
        score = np.nan

    print("\nNumber of clusters:", number_of_clusters)

    print("Noise reviews:", noise_count)

    print(
        "Noise percentage:",
        round(noise_percentage, 2)
    )

    print(
        "Silhouette score:",
        round(score, 4) if not np.isnan(score) else "N/A"
    )

    results.append({
        "min_cluster_size": params["min_cluster_size"],
        "min_samples": params["min_samples"],
        "clusters": number_of_clusters,
        "noise_count": noise_count,
        "noise_percentage": round(noise_percentage, 2),
        "silhouette_score": score
    })

# --------------------------------------------------
# 4. COMPARE ALL EXPERIMENTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

results_df.to_csv(
    "data/hdbscan_experiments.csv",
    index=False
)

print("\nResults saved to data/hdbscan_experiments.csv")
