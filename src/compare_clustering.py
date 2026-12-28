
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------------------------------
# 1. LOAD BOTH DATASETS
# --------------------------------------------------

original_df = pd.read_csv("data/reviews_cleaned.csv")
original_embeddings = np.load("data/review_embeddings.npy")

experimental_df = pd.read_csv("data/reviews_experimental.csv")
experimental_embeddings = np.load(
    "data/review_embeddings_experimental.npy"
)

# --------------------------------------------------
# 2. FUNCTION TO EVALUATE CLUSTERING
# --------------------------------------------------

def evaluate_clustering(name, df, embeddings):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    kmeans = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(embeddings)

    df = df.copy()
    df["cluster"] = labels

    # Cluster sizes
    print("\nCluster sizes:")

    print(
        df["cluster"]
        .value_counts()
        .sort_index()
    )

    # Average rating
    print("\nAverage rating per cluster:")

    print(
        df.groupby("cluster")["rating"]
        .mean()
        .round(2)
    )

    # Silhouette score
    score = silhouette_score(
        embeddings,
        labels,
        sample_size=1000,
        random_state=42
    )

    print("\nSilhouette score:", round(score, 4))

    # Rating distribution
    print("\nRating distribution:")

    print(
        pd.crosstab(
            df["cluster"],
            df["rating"],
            normalize="index"
        ).mul(100).round(1)
    )

    return score


# --------------------------------------------------
# 3. EVALUATE ORIGINAL DATASET
# --------------------------------------------------

original_score = evaluate_clustering(
    "ORIGINAL DATASET",
    original_df,
    original_embeddings
)

# --------------------------------------------------
# 4. EVALUATE EXPERIMENTAL DATASET
# --------------------------------------------------

experimental_score = evaluate_clustering(
    "EXPERIMENTAL DATASET",
    experimental_df,
    experimental_embeddings
)

# --------------------------------------------------
# 5. COMPARE RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

print("Original silhouette score:", round(original_score, 4))

print(
    "Experimental silhouette score:",
    round(experimental_score, 4)
)

print(
    "Difference:",
    round(experimental_score - original_score, 4)
)
