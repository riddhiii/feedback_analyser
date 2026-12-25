
import pandas as pd
import re
import html

df = pd.read_csv("data/reviews_cleaned.csv")

print("Total reviews:", len(df))

# --------------------------------------------------
# 1. NORMALIZE REVIEW TEXT
# --------------------------------------------------

def normalize_text(text):

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["normalized_review"] = df["review_text"].apply(normalize_text)

df["word_count"] = (
    df["normalized_review"].str.split().str.len()
)

# --------------------------------------------------
# 2. DEFINE GENERIC REVIEWS
# --------------------------------------------------

generic_reviews = {
    "works great",
    "great product",
    "excellent",
    "love it",
    "five stars",
    "four stars",
    "three stars",
    "good product",
    "very good",
    "as expected",
    "perfect",
    "awesome",
    "good quality",
    "highly recommend",
    "pretty good",
    "great",
    "good",
    "excellent product",
    "no complaints",
    "does the job",
    "it works",
    "works perfectly"
}

# Only flag reviews whose entire normalized text
# matches a generic expression.

df["is_generic_only"] = (
    df["normalized_review"].isin(generic_reviews)
)

# --------------------------------------------------
# 3. IDENTIFY SHORT BUT INFORMATIVE REVIEWS
# --------------------------------------------------

df["is_short"] = df["word_count"] <= 5

# Short reviews that are NOT generic
df["short_informative"] = (
    df["is_short"] & ~df["is_generic_only"]
)

# --------------------------------------------------
# 4. REVIEW QUALITY SUMMARY
# --------------------------------------------------

print("\n--- REVIEW QUALITY ANALYSIS ---")

print(
    "Generic-only reviews:",
    df["is_generic_only"].sum()
)

print(
    "Short reviews:",
    df["is_short"].sum()
)

print(
    "Short but potentially informative reviews:",
    df["short_informative"].sum()
)

print(
    "Detailed reviews:",
    (df["word_count"] > 20).sum()
)

# --------------------------------------------------
# 5. INSPECT GENERIC REVIEWS
# --------------------------------------------------

print("\n--- GENERIC-ONLY REVIEW EXAMPLES ---")

for _, row in df[df["is_generic_only"]].head(20).iterrows():

    print("\nTitle:", row["title"])
    print("Review:", row["review_text"])
    print("Rating:", row["rating"])

    print("-" * 50)

# --------------------------------------------------
# 6. INSPECT SHORT BUT INFORMATIVE REVIEWS
# --------------------------------------------------

print("\n--- SHORT BUT INFORMATIVE EXAMPLES ---")

for _, row in df[df["short_informative"]].head(20).iterrows():

    print("\nTitle:", row["title"])
    print("Review:", row["review_text"])
    print("Rating:", row["rating"])

    print("-" * 50)

# --------------------------------------------------
# 7. SAVE ANALYSIS
# --------------------------------------------------

df.to_csv(
    "data/review_quality_analysis.csv",
    index=False
)

print("\nAnalysis completed!")
print("Saved to data/review_quality_analysis.csv")
