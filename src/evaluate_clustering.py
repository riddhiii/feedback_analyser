import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

embeddings = np.load("data/review_embeddings.npy")

k_values=range(2, 11)
inertias = []
silhouette_scores=[]
for k in k_values:
    print(f"\nTesting K = {k}")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(embeddings)
    inertia = kmeans.inertia_

    score = silhouette_score(
        embeddings,
        labels,
        sample_size=1000,
        random_state=42
    )
    inertias.append(inertia)
    silhouette_scores.append(score)

    print("Inertia:", round(inertia, 2))
    print("Silhouette Score:", round(score, 4))

plt.figure(figsize=(8, 5))

plt.plot(k_values, inertias, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(k_values)
plt.grid(True)

plt.tight_layout()
plt.savefig("data/elbow_method.png")
plt.show()


plt.figure(figsize=(8, 5))

plt.plot(k_values, silhouette_scores, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs K")
plt.xticks(k_values)
plt.grid(True)

plt.tight_layout()
plt.savefig("data/silhouette_scores.png")
plt.show()

best_index = np.argmax(silhouette_scores)
best_k = list(k_values)[best_index]

print("\nBest K by silhouette score:", best_k)
print("Highest silhouette score:",
      round(silhouette_scores[best_index], 4))