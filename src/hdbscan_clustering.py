
import pandas as pd
import numpy as np
import hdbscan

from sklearn.metrics import silhouette_score



df = pd.read_csv("data/reviews_experimental.csv")

embeddings = np.load(
    "data/review_embeddings_experimental.npy"
)

print("Dataset shape:", df.shape)
print("Embedding shape:", embeddings.shape)

if len(df) != len(embeddings):
    raise ValueError("Dataset and embedding counts do not match!")


clusterer = hdbscan.HDBSCAN(
    min_cluster_size=25,
    min_samples=5,
    metric="euclidean",
    cluster_selection_method="eom"
)

print("\nTraining HDBSCAN...")

labels = clusterer.fit_predict(embeddings)

df["cluster"] = labels



print("\n--- CLUSTER DISTRIBUTION ---")

cluster_counts = df["cluster"].value_counts().sort_index()

print(cluster_counts)

number_of_clusters = len(set(labels)) - (1 if -1 in labels else 0)

noise_count = (labels == -1).sum()

print("\nNumber of clusters:", number_of_clusters)

print(
    "Noise points:",
    noise_count,
    f"({noise_count / len(df) * 100:.2f}%)"
)


print("\n--- CLUSTER SUMMARY ---")

for cluster_id in sorted(set(labels)):

    cluster_reviews = df[df["cluster"] == cluster_id]

    if cluster_id == -1:
        print("\n--- NOISE / UNASSIGNED REVIEWS ---")
    else:
        print(f"\n--- CLUSTER {cluster_id} ---")

    print("Number of reviews:", len(cluster_reviews))

    print(
        "Average rating:",
        round(cluster_reviews["rating"].mean(), 2)
    )

    print("\nSample reviews:")

    samples = cluster_reviews.sample(
        n=min(5, len(cluster_reviews)),
        random_state=42
    )

    for _, row in samples.iterrows():

        print("\nRating:", row["rating"])
        print("Title:", row["title"])
        print("Review:", row["review_text"][:300])

        print("-" * 50)



print("\n--- RATING DISTRIBUTION BY CLUSTER ---")

rating_distribution = pd.crosstab(
    df["cluster"],
    df["rating"],
    normalize="index"
) * 100

print(rating_distribution.round(1))



clustered_mask = labels != -1

clustered_embeddings = embeddings[clustered_mask]
clustered_labels = labels[clustered_mask]

unique_clusters = np.unique(clustered_labels)

print("\n--- CLUSTERING EVALUATION ---")

if len(unique_clusters) >= 2:

    score = silhouette_score(
        clustered_embeddings,
        clustered_labels,
        sample_size=min(1000, len(clustered_labels)),
        random_state=42
    )

    print("Silhouette score:", round(score, 4))

else:
    print("Silhouette score cannot be calculated.")
    print("HDBSCAN found fewer than two non-noise clusters.")


df.to_csv(
    "data/reviews_hdbscan.csv",
    index=False
)

print("\nHDBSCAN clustering completed!")
print("Saved to data/reviews_hdbscan.csv")
