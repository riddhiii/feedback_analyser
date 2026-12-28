
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# 1. Load data
reviews = pd.read_csv("data/reviews_cleaned.csv")
embeddings = np.load("data/review_embeddings.npy")

if len(reviews) != len(embeddings):
    raise ValueError("Number of reviews and embeddings do not match!")

print(f"Loaded {len(reviews)} reviews.")
print(f"Embedding shape: {embeddings.shape}")


# 2. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 3. Semantic search function with sentiment filtering
def search_reviews(query, top_k=5, sentiment=None):

    # Convert query into an embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    similarities = embeddings @ query_embedding

    # Create a copy of the review dataset
    results = reviews.copy()
    results["similarity"] = similarities

    # Apply sentiment filter if requested
    if sentiment == "positive":
        results = results[results["rating"] >= 4]

    elif sentiment == "negative":
        results = results[results["rating"] <= 2]

    elif sentiment is not None:
        raise ValueError("Sentiment must be 'positive', 'negative', or None.")

    # Sort by similarity and return top results
    results = results.sort_values(
        by="similarity",
        ascending=False
    ).head(top_k)

    return results


# 4. Interactive search loop
print("\nCustomer Feedback Semantic Search")
print("Sentiment options: positive / negative / all")
print("Type 'exit' to stop.")

while True:

    query = input("\nEnter your question: ").strip()

    if query.lower() == "exit":
        print("Search ended.")
        break

    if not query:
        print("Please enter a question.")
        continue

    sentiment = input(
        "Filter sentiment (positive/negative/all): "
    ).strip().lower()

    if sentiment == "all":
        sentiment = None

    try:
        results = search_reviews(
            query,
            top_k=5,
            sentiment=sentiment
        )

        if results.empty:
            print("No matching reviews found.")
            continue

        print("\nTop matching reviews:")

        for rank, (_, review) in enumerate(
            results.iterrows(), start=1
        ):
            print(f"\n--- Result {rank} ---")
            print(f"Similarity: {review['similarity']:.4f}")
            print(f"Rating: {review['rating']}")
            print(f"Product ID: {review['product_id']}")
            print(f"Review: {review['review_text']}")

    except ValueError as error:
        print(error)
