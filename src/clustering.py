
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans


df = pd.read_csv("data/reviews_cleaned.csv")
embeddings = np.load("data/review_embeddings.npy")

print("Dataset shape:", df.shape)
print("Embeddings shape:", embeddings.shape)

if len(df) != len(embeddings):
    raise ValueError("Review and embedding counts do not match!")


kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

print("\nTraining KMeans...")

df["cluster"] = kmeans.fit_predict(embeddings)


print("\nReviews per cluster:")

print(
    df["cluster"]
    .value_counts()
    .sort_index()
)

print("\n--- CLUSTER SUMMARY ---")

for cluster_id in range(5):

    cluster_reviews = df[df["cluster"] == cluster_id]

    print(f"\n--- Cluster {cluster_id} ---")

    print("Number of reviews:", len(cluster_reviews))

    print(
        "Average rating:",
        round(cluster_reviews["rating"].mean(), 2)
    )

    print("\nSample reviews:")

    for _, row in cluster_reviews.head(5).iterrows():

        print("\nRating:", row["rating"])
        print("Title:", row["title"])
        print("Review:", row["review_text"][:250])

print("\n--- RATING DISTRIBUTION BY CLUSTER ---")

rating_distribution = pd.crosstab(
    df["cluster"],
    df["rating"],
    normalize="index"
) * 100

print(rating_distribution.round(1))

print("\n--- DETAILED CLUSTER INSPECTION ---")

for cluster_id in range(5):

    cluster_reviews = df[df["cluster"] == cluster_id]

    sample_reviews = cluster_reviews.sample(
        n=min(15, len(cluster_reviews)),
        random_state=42
    )

    print(f"\n\n{'=' * 70}")
    print(f"DETAILED INSPECTION: CLUSTER {cluster_id}")
    print(f"{'=' * 70}")

    for index, row in sample_reviews.iterrows():

        print("\nRating:", row["rating"])
        print("Title:", row["title"])
        print("Review:", row["review_text"][:400])

        print("-" * 70)

df.to_csv(
    "data/reviews_clustered.csv",
    index=False
)

print("\nClustering completed!")
print("Saved to data/reviews_clustered.csv")
