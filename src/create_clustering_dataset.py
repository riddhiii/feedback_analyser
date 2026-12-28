
import pandas as pd
import numpy as np
import re

# Load original data and quality analysis
df = pd.read_csv("data/reviews_cleaned.csv")
quality = pd.read_csv("data/review_quality_analysis.csv")

# Load existing embeddings
embeddings = np.load("data/review_embeddings.npy")

if len(df) != len(quality) or len(df) != len(embeddings):
    raise ValueError("Dataset and embedding counts do not match!")

# --------------------------------------------------
# 1. NORMALIZE TITLES
# --------------------------------------------------

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["normalized_title"] = df["title"].apply(normalize_text)

# --------------------------------------------------
# 2. IDENTIFY GENERIC TITLES
# --------------------------------------------------

generic_titles = {
    "five stars",
    "four stars",
    "three stars",
    "two stars",
    "one star",
    "good",
    "great",
    "excellent",
    "perfect",
    "awesome",
    "good quality",
    "great product",
    "good product",
    "love it",
    "as expected",
    "highly recommend"
}

df["generic_title"] = df["normalized_title"].isin(
    generic_titles
)

# --------------------------------------------------
# 3. IDENTIFY LOW-INFORMATION REVIEWS
# --------------------------------------------------

df["generic_review"] = quality["is_generic_only"]

df["remove_review"] = (
    df["generic_title"] & df["generic_review"]
)

print("Original reviews:", len(df))
print("Generic titles:", df["generic_title"].sum())
print("Generic reviews:", df["generic_review"].sum())
print("Reviews selected for removal:", df["remove_review"].sum())

# --------------------------------------------------
# 4. CREATE EXPERIMENTAL DATASET
# --------------------------------------------------

filtered_df = df[~df["remove_review"]].copy()

# Preserve the matching embeddings
filtered_embeddings = embeddings[
    (~df["remove_review"]).to_numpy()
]

print("\n--- EXPERIMENTAL DATASET ---")

print("Remaining reviews:", len(filtered_df))
print("Removed reviews:", len(df) - len(filtered_df))
print("Embedding shape:", filtered_embeddings.shape)

# --------------------------------------------------
# 5. SAVE EXPERIMENTAL FILES
# --------------------------------------------------

filtered_df = filtered_df.drop(
    columns=[
        "normalized_title",
        "generic_title",
        "generic_review",
        "remove_review"
    ]
)

filtered_df.to_csv(
    "data/reviews_experimental.csv",
    index=False
)

np.save(
    "data/review_embeddings_experimental.npy",
    filtered_embeddings
)

print("\nExperimental dataset created successfully!")
