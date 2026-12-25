
import pandas as pd
import re

# 1. Load the original dataset
df = pd.read_csv("data/reviews_raw.csv")

print("Original dataset shape:", df.shape)

# 2. Remove rows with missing essential information
df = df.dropna(subset=["product_id", "rating", "review_text"])

# 3. Remove empty reviews
df["review_text"] = df["review_text"].astype(str).str.strip()
df = df[df["review_text"] != ""]

# 4. Remove duplicate reviews
df = df.drop_duplicates(
    subset=["product_id", "review_text"]
)

# 5. Clean unnecessary whitespace
def clean_text(text):
    text = str(text)

    # Replace multiple spaces, tabs and newlines with one space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


df["title"] = df["title"].fillna("").apply(clean_text)
df["review_text"] = df["review_text"].apply(clean_text)

# 6. Combine title and review text
df["combined_text"] = (
    df["title"].str.rstrip(" .!?")
    + ". "
    + df["review_text"].str.lstrip(" .!?")
).str.strip()

# 7. Remove reviews that contain no meaningful text
df = df[df["combined_text"].str.len() > 1]

# 8. Save the cleaned dataset
df.to_csv("data/reviews_cleaned.csv", index=False)

# 9. Display results
print("\nPreprocessing completed!")
print("Cleaned dataset shape:", df.shape)

print("\nSample cleaned reviews:")
for _, row in df.head(5).iterrows():
    print("\nRating:", row["rating"])
    print("Combined text:", row["combined_text"][:250])

print("\nCleaned dataset saved to data/reviews_cleaned.csv")


import pandas as pd

raw = pd.read_csv("data/reviews_raw.csv")
cleaned = pd.read_csv("data/reviews_cleaned.csv")

print("Original:", len(raw))
print("Cleaned:", len(cleaned))

print("\nMissing values in original:")
print(raw.isnull().sum())

print("\nEmpty review texts:")
print((raw["review_text"].fillna("").str.strip() == "").sum())

print("\nDuplicate product-review combinations:")
print(raw.duplicated(subset=["product_id", "review_text"]).sum())
