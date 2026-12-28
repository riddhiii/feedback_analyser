
from pathlib import Path
import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"



reviews = pd.read_csv(PROJECT_ROOT / "data" / "reviews_cleaned.csv")

aspect_summary = pd.read_csv(
    PROJECT_ROOT / "data" / "aspect_summary.csv"
)

print(f"Loaded {len(reviews)} customer reviews.")
print(f"Loaded {len(aspect_summary)} aspect categories.")



# Separate reviews using their star ratings.
negative_reviews = reviews[reviews["rating"] <= 2]
positive_reviews = reviews[reviews["rating"] >= 4]

# Select a small, reproducible sample.
negative_samples = negative_reviews.sample(
    n=min(8, len(negative_reviews)),
    random_state=42
)

positive_samples = positive_reviews.sample(
    n=min(8, len(positive_reviews)),
    random_state=42
)

def format_reviews(dataframe):
    formatted = []

    for _, row in dataframe.iterrows():
        title = str(row.get("title", ""))
        review = str(row["review_text"])

        # Limit the length of each review in the prompt.
        review = review[:400]

        formatted.append(
            f"Rating: {row['rating']}/5\n"
            f"Title: {title}\n"
            f"Review: {review}"
        )

    return "\n\n".join(formatted)


negative_evidence = format_reviews(negative_samples)
positive_evidence = format_reviews(positive_samples)




aspect_summary_text = aspect_summary.to_string(index=False)

rating_distribution = (
    reviews["rating"]
    .value_counts()
    .sort_index()
    .to_string()
)



system_prompt = """
You are an experienced customer feedback analyst.

Your job is to analyze customer reviews and produce
a professional business intelligence report.

IMPORTANT RULES:

1. Base your conclusions only on the supplied data.
2. Never invent customer complaints, statistics, or trends.
3. Distinguish between measured statistics and interpretations.
4. Overall star ratings are only proxies for sentiment.
   They do not necessarily represent sentiment toward
   every individual product aspect.
5. The supplied review examples are a small sample,
   not a statistically representative sample.
6. Mention limitations of keyword-based aspect detection.
7. Give practical, specific recommendations.
8. Do not claim that the dataset represents all customers.
9. Never invent specific incidents, timelines, product failures,
   customer experiences, or quotations.

10. Only describe a complaint as observed if it appears in
    the supplied review examples or dataset statistics.

11. Aspect sentiment percentages are based on the overall
    star rating of reviews mentioning an aspect. Do not
    interpret them as direct aspect-specific sentiment.

12. Do not call an issue systematic or widespread based
    solely on its percentage. Consider the number of mentions.

13. The dataset contains multiple electronics product types.
    Do not describe all reviews as feedback about one product.
"""


user_prompt = f"""
Analyze the following customer feedback dataset.

## DATASET OVERVIEW

Total reviews: {len(reviews)}

## OVERALL RATING DISTRIBUTION

{rating_distribution}

## ASPECT-WISE ANALYSIS

{aspect_summary_text}

The aspect statistics contain:
- Total mentions
- Positive percentage
- Negative percentage
- Neutral percentage

## POSITIVE REVIEW EXAMPLES

{positive_evidence}

## NEGATIVE REVIEW EXAMPLES

{negative_evidence}

## REPORT STRUCTURE

Write a professional report using these sections:

# Customer Feedback Analysis Report

## 1. Executive Summary
Summarize the overall customer feedback.

## 2. Customer Satisfaction
Discuss the rating distribution and what it suggests.

## 3. Aspect-wise Analysis
Discuss the most frequently mentioned aspects.
Identify areas with relatively high negative sentiment.

## 4. Positive Customer Experiences
Explain what customers appear to appreciate.

## 5. Major Customer Pain Points
Identify the most important problems suggested by the data.

## 6. Business Recommendations
Give 4-6 practical recommendations based on the evidence.

## 7. Limitations
Explain that aspect sentiment is approximated using overall
star ratings, not a separate sentiment classifier for each aspect.

Keep the report informative and specific.
Avoid generic business advice.
"""


# --------------------------------------------------
# 6. GENERATE THE REPORT USING GROQ
# --------------------------------------------------

print("\nGenerating customer feedback report...")

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ],
    temperature=0.3,
    max_completion_tokens=2500
)

report = response.choices[0].message.content


# --------------------------------------------------
# 7. SAVE THE REPORT
# --------------------------------------------------

reports_directory = PROJECT_ROOT / "reports"
reports_directory.mkdir(exist_ok=True)

report_path = reports_directory / "customer_feedback_report.md"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

print("\nReport generated successfully!")
print(f"Saved at: {report_path}")

print("\n========== GENERATED REPORT ==========\n")
print(report)
