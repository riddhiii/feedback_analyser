import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

df= pd.read_csv("data/reviews_cleaned.csv")

texts= df["combined_text"].fillna("").astype(str).tolist()
print("total number of reviews:", len(texts))
model= SentenceTransformer("all-MiniLM-L6-v2")

print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)


np.save("data/review_embeddings.npy", embeddings)

print("\nEmbedding generation completed!")
print("Embedding shape:", embeddings.shape)

print("\nFirst review:")
print(texts[0])

print("\nFirst 10 values of its embedding:")
print(embeddings[0][:10])

print("\nEmbeddings saved to data/review_embeddings.npy")