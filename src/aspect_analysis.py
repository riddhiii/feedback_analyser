
import re
import pandas as pd


# 1. Load cleaned reviews
reviews = pd.read_csv("data/reviews_cleaned.csv")

print(f"Loaded {len(reviews)} reviews.")


# 2. Define the aspects we want to detect
aspects = {
    "Battery Life": [
        "battery", "battery life", "battery backup",
        "holds a charge", "hold a charge", "battery drain"
    ],

    "Sound Quality": [
        "sound", "audio", "bass", "volume",
        "speaker", "headphones", "earbuds"
    ],

    "Charging": [
        "charging", "charger", "charging cable",
        "charging speed", "charges slowly",
        "fast charging", "charge time"
    ],

    "Durability": [
        "durable", "durability", "broke", "broken",
        "stopped working", "quit working", "defective",
        "fell apart", "wear and tear"
    ],

    "Connectivity": [
        "bluetooth", "wifi", "wi-fi", "connection",
        "disconnect", "pairing", "signal"
    ],

    "Customer Service": [
        "customer service", "customer support",
        "technical support", "refund", "replacement",
        "warranty", "support team"
    ],

    "Ease of Use": [
        "easy to use", "easy to install", "easy setup",
        "difficult to use", "complicated", "user friendly"
    ],

    "Delivery and Packaging": [
        "delivery", "shipping", "packaging",
        "packaged", "arrived damaged", "arrived late"
    ],

    "Fit and Comfort": [
        "comfortable", "uncomfortable", "fits well",
        "does not fit", "too tight", "too loose",
        "falling out", "fit my ears"
    ]
}


# 3. Prepare sentiment labels using star ratings
def get_sentiment(rating):

    if rating >= 4:
        return "Positive"

    elif rating <= 2:
        return "Negative"

    else:
        return "Neutral"


reviews["sentiment"] = reviews["rating"].apply(get_sentiment)


# 4. Detect aspects in each review
aspect_records = []

for _, review in reviews.iterrows():

    text = str(review["review_text"]).lower()

    # Remove HTML tags and normalize whitespace
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    for aspect, keywords in aspects.items():

        # Check whether at least one keyword matches
        pattern = r"\b(?:" + "|".join(
            re.escape(keyword) for keyword in keywords
        ) + r")\b"

        if re.search(pattern, text):

            aspect_records.append({
                "product_id": review["product_id"],
                "rating": review["rating"],
                "sentiment": review["sentiment"],
                "aspect": aspect,
                "review_text": review["review_text"]
            })


# 5. Convert detected aspects into a DataFrame
aspect_reviews = pd.DataFrame(aspect_records)

if aspect_reviews.empty:
    raise ValueError("No aspects were detected. Check the keyword list.")

print(f"\nReviews with at least one detected aspect: "
      f"{aspect_reviews['review_text'].nunique()}")

print(f"Total aspect mentions: {len(aspect_reviews)}")


# 6. Calculate aspect-level statistics
aspect_summary = (
    aspect_reviews
    .groupby("aspect")
    .agg(
        total_mentions=("aspect", "size"),
        positive=("sentiment", lambda x: (x == "Positive").sum()),
        negative=("sentiment", lambda x: (x == "Negative").sum()),
        neutral=("sentiment", lambda x: (x == "Neutral").sum())
    )
    .reset_index()
)

# Calculate percentages within each aspect
aspect_summary["positive_pct"] = (
    aspect_summary["positive"] /
    aspect_summary["total_mentions"] * 100
).round(1)

aspect_summary["negative_pct"] = (
    aspect_summary["negative"] /
    aspect_summary["total_mentions"] * 100
).round(1)

aspect_summary["neutral_pct"] = (
    aspect_summary["neutral"] /
    aspect_summary["total_mentions"] * 100
).round(1)

# Sort aspects by frequency
aspect_summary = aspect_summary.sort_values(
    by="total_mentions",
    ascending=False
)


# 7. Display results
print("\n========== ASPECT ANALYSIS ==========")

print(
    aspect_summary[
        [
            "aspect",
            "total_mentions",
            "positive_pct",
            "negative_pct",
            "neutral_pct"
        ]
    ].to_string(index=False)
)


# 8. Save results
aspect_reviews.to_csv(
    "data/review_aspects.csv",
    index=False
)

aspect_summary.to_csv(
    "data/aspect_summary.csv",
    index=False
)

print("\nAnalysis completed!")
print("Detailed results: data/review_aspects.csv")
print("Aspect summary: data/aspect_summary.csv")
