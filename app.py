
from pathlib import Path
from io import BytesIO
import os
import re
import html
import hashlib

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq


# =========================================================
# 1. APP CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="CustomerFeedbackAnalyst",
    page_icon="📊",
    layout="wide"
)


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0B1020;
    color: #E6E9F2;
}

/* Content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Headings */
h1, h2, h3 {
    color: #F1F3FA !important;
    font-weight: 700;
    letter-spacing: -0.5px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #11182B;
    border-right: 1px solid #252E45;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #151E33;
    border: 1px solid #293550;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(0, 0, 0, 0.15);
}

div[data-testid="stMetricLabel"] {
    color: #9BA8C2 !important;
}

div[data-testid="stMetricValue"] {
    color: #A5B4FC !important;
    font-weight: 750;
}

/* Buttons */
.stButton > button {
    background-color: #6366F1;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #818CF8;
    color: white;
    border: none;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #AAB4CA;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #A5B4FC;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #293550;
    border-radius: 12px;
    overflow: hidden;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #151E33;
    border: 1px dashed #6366F1;
    border-radius: 12px;
    padding: 12px;
}

/* Download buttons */
.stDownloadButton > button {
    background-color: #151E33;
    color: #A5B4FC;
    border: 1px solid #6366F1;
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)




# =========================================================
# 2. ASPECT DEFINITIONS
# =========================================================

ASPECT_KEYWORDS = {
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
        "delivery", "shipping", "packaging", "packaged",
        "arrived damaged", "arrived late"
    ],
    "Fit and Comfort": [
        "comfortable", "uncomfortable", "fits well",
        "does not fit", "too tight", "too loose",
        "falling out", "fit my ears"
    ]
}


# =========================================================
# 3. DATA LOADING AND VALIDATION
# =========================================================

def prepare_reviews(dataframe):
    """
    Standardizes column names, validates the required
    fields, and removes unusable review rows.
    """

    df = dataframe.copy()

    # Make column names consistent.
    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    # Accept common alternatives for review text.
    if "review_text" not in df.columns and "text" in df.columns:
        df = df.rename(columns={"text": "review_text"})

    if "review_text" not in df.columns:
        raise ValueError(
            "CSV must contain a 'review_text' or 'text' column."
        )

    if "rating" not in df.columns:
        raise ValueError(
            "CSV must contain a 'rating' column."
        )

    if "title" not in df.columns:
        df["title"] = ""

    # Convert rating to numeric.
    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    # Convert review fields to strings and clean whitespace.
    df["review_text"] = (
        df["review_text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["title"] = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Remove HTML tags and decode HTML entities.
    df["review_text"] = df["review_text"].apply(
        lambda value: html.unescape(
            re.sub(r"<[^>]+>", " ", value)
        )
    )

    df["review_text"] = (
        df["review_text"]
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Keep only valid ratings and non-empty reviews.
    df = df.dropna(subset=["rating"])

    df = df[
        df["rating"].between(1, 5)
        & (df["review_text"] != "")
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid reviews found. Check your ratings and review text."
        )

    return df.reset_index(drop=True)


# =========================================================
# 4. ASPECT ANALYSIS
# =========================================================

def detect_aspects(reviews):
    """
    Detects aspect keywords in each review and calculates
    sentiment using the overall star rating as a proxy.
    """

    aspect_records = []

    for review_id, row in reviews.iterrows():

        text = row["review_text"].lower()

        # Include title in matching as well.
        text = str(row["title"]).lower() + " " + text

        for aspect, keywords in ASPECT_KEYWORDS.items():

            matched_keywords = [
                keyword
                for keyword in keywords
                if re.search(
                    r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
                    text
                )
            ]

            if matched_keywords:

                if row["rating"] >= 4:
                    sentiment = "Positive"
                elif row["rating"] <= 2:
                    sentiment = "Negative"
                else:
                    sentiment = "Neutral"

                aspect_records.append({
                    "review_id": review_id,
                    "aspect": aspect,
                    "rating": row["rating"],
                    "sentiment": sentiment,
                    "matched_keywords": ", ".join(matched_keywords),
                    "review_text": row["review_text"]
                })

    aspect_details = pd.DataFrame(aspect_records)

    # Ensure all nine aspects appear, even if an aspect
    # has no matching reviews.
    summary_records = []

    for aspect in ASPECT_KEYWORDS:

        if aspect_details.empty:
            aspect_data = pd.DataFrame()
        else:
            aspect_data = aspect_details[
                aspect_details["aspect"] == aspect
            ]

        total = len(aspect_data)

        if total == 0:
            positive = negative = neutral = 0
        else:
            positive = (
                aspect_data["sentiment"] == "Positive"
            ).sum()

            negative = (
                aspect_data["sentiment"] == "Negative"
            ).sum()

            neutral = (
                aspect_data["sentiment"] == "Neutral"
            ).sum()

        summary_records.append({
            "aspect": aspect,
            "total_mentions": total,
            "positive_pct": round(positive / total * 100, 1) if total else 0,
            "negative_pct": round(negative / total * 100, 1) if total else 0,
            "neutral_pct": round(neutral / total * 100, 1) if total else 0
        })

    aspect_summary = pd.DataFrame(summary_records)

    return aspect_details, aspect_summary


# =========================================================
# 5. GROQ REPORT GENERATION
# =========================================================

def generate_report(reviews, aspect_summary):

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Check your project .env file."
        )

    client = Groq(api_key=api_key)

    # Rating distribution.
    rating_distribution = (
        reviews["rating"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Select examples with a fixed seed.
    negative = reviews[reviews["rating"] <= 2]
    positive = reviews[reviews["rating"] >= 4]

    negative = negative.sample(
        n=min(8, len(negative)),
        random_state=42
    )

    positive = positive.sample(
        n=min(8, len(positive)),
        random_state=42
    )

    def format_examples(dataframe):
        examples = []

        for _, row in dataframe.iterrows():
            examples.append(
                f"Rating: {row['rating']}/5\n"
                f"Title: {row['title']}\n"
                f"Review: {row['review_text'][:350]}"
            )

        return "\n\n".join(examples)

    aspect_text = aspect_summary.to_string(index=False)

    system_prompt = """
    You are an experienced customer feedback analyst.

    Create an evidence-based business intelligence report.

    STRICT RULES:
    1. Use only the supplied dataset and examples.
    2. Never invent statistics, incidents, timelines,
       product failures, customer experiences or quotations.
    3. Distinguish measured facts from interpretations.
    4. Aspect sentiment is approximated using overall star
       ratings. It is NOT direct aspect-specific sentiment.
    5. The dataset may contain multiple product types.
       Do not assume all reviews describe one product.
    6. Do not call an issue widespread or systematic based
       only on a percentage.
    7. Mention the limitations of keyword-based detection.
    8. Give practical recommendations grounded in evidence.
    """

    user_prompt = f"""
    Analyze this customer feedback dataset.

    TOTAL REVIEWS: {len(reviews)}

    RATING DISTRIBUTION:
    {rating_distribution}

    ASPECT ANALYSIS:
    {aspect_text}

    POSITIVE REVIEW EXAMPLES:
    {format_examples(positive)}

    NEGATIVE REVIEW EXAMPLES:
    {format_examples(negative)}

    Generate a professional report with these sections:

    # Customer Feedback Analysis Report

    ## 1. Executive Summary
    ## 2. Customer Satisfaction
    ## 3. Aspect-wise Analysis
    ## 4. Positive Customer Experiences
    ## 5. Major Customer Pain Points
    ## 6. Business Recommendations
    ## 7. Limitations

    Be specific, concise and evidence-based.
    Do not invent details absent from the supplied evidence.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_completion_tokens=3000
    )

    return response.choices[0].message.content


# =========================================================
# 6. LOAD THE USER'S DATASET
# =========================================================

st.sidebar.title("CustomerFeedbackAnalyst")

st.sidebar.caption(
    "AI-powered customer feedback intelligence"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload customer reviews",
    type=["csv"],
    help="CSV must contain rating and review_text columns."
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()
    dataset_key = hashlib.sha256(file_bytes).hexdigest()

    try:
        raw_data = pd.read_csv(BytesIO(file_bytes))
        reviews = prepare_reviews(raw_data)
        dataset_name = uploaded_file.name

    except Exception as error:
        st.error(f"Could not load your CSV: {error}")
        st.stop()

else:

    # Use the existing cleaned dataset as the default.
    default_path = PROJECT_ROOT / "data" / "reviews_cleaned.csv"

    if default_path.exists():

        try:
            raw_data = pd.read_csv(default_path)
            reviews = prepare_reviews(raw_data)
            dataset_name = "Existing project dataset"

            dataset_key = hashlib.sha256(
                raw_data.to_csv(index=False).encode("utf-8")
            ).hexdigest()

        except Exception as error:
            st.error(f"Could not load the default dataset: {error}")
            st.stop()

    else:
        st.title("CustomerFeedbackAnalyst")
        st.info("Upload a CSV file to get started.")
        st.stop()


# =========================================================
# 7. RUN ANALYSIS
# =========================================================

aspect_details, aspect_summary = detect_aspects(reviews)

if (
    "report_dataset_key" in st.session_state
    and st.session_state["report_dataset_key"] != dataset_key
):
    st.session_state.pop("generated_report", None)
    st.session_state.pop("report_dataset_key", None)


# =========================================================
# 8. APP HEADER
# =========================================================

st.title("📊 CustomerFeedbackAnalyst")

st.markdown(
    "Turn customer reviews into actionable business insights "
    "using NLP, aspect analysis and Generative AI."
)

st.caption(f"Current dataset: {dataset_name}")

st.divider()


# =========================================================
# 9. OVERVIEW METRICS
# =========================================================

total_reviews = len(reviews)

average_rating = reviews["rating"].mean()

positive_count = (reviews["rating"] >= 4).sum()
negative_count = (reviews["rating"] <= 2).sum()

reviews_with_aspects = (
    aspect_details["review_id"].nunique()
    if not aspect_details.empty else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", f"{total_reviews:,}")
col2.metric("Average Rating", f"{average_rating:.2f} / 5")
col3.metric("Positive Reviews", f"{positive_count:,}")
col4.metric("Reviews with Detected Aspects", f"{reviews_with_aspects:,}")


# =========================================================
# 10. NAVIGATION TABS
# =========================================================

overview_tab, aspects_tab, report_tab, data_tab = st.tabs([
    "Overview",
    "Aspect Analysis",
    "AI Reports",
    "Review Dataset"
])


# =========================================================
# 11. OVERVIEW TAB
# =========================================================

with overview_tab:

    st.subheader("Customer Satisfaction")

    left, right = st.columns(2)

    with left:

        st.markdown("**Rating Distribution**")

        rating_counts = (
            reviews["rating"]
            .value_counts()
            .sort_index()
        )

        rating_chart = rating_counts.rename_axis(
            "Rating"
        ).reset_index(name="Number of Reviews")

        st.bar_chart(
            rating_chart,
            x="Rating",
            y="Number of Reviews"
        )

    with right:

        st.markdown("**Overall Review Sentiment (Rating Proxy)**")

        sentiment_counts = pd.Series({
            "Positive (4–5 stars)": positive_count,
            "Neutral (3 stars)": (reviews["rating"] == 3).sum(),
            "Negative (1–2 stars)": negative_count
        })

        sentiment_chart = sentiment_counts.rename_axis(
            "Sentiment"
        ).reset_index(name="Number of Reviews")

        st.bar_chart(
            sentiment_chart,
            x="Sentiment",
            y="Number of Reviews"
        )

    st.divider()

    st.subheader("Most Discussed Aspects")

    top_aspects = aspect_summary.sort_values(
        "total_mentions",
        ascending=False
    )

    st.bar_chart(
        top_aspects,
        x="aspect",
        y="total_mentions"
    )

    st.caption(
        "Aspect detection is keyword-based. A review can mention "
        "more than one aspect."
    )


# =========================================================
# 12. ASPECT EXPLORER TAB
# =========================================================

with aspects_tab:

    st.subheader("Explore Customer Feedback by Aspect")

    selected_aspect = st.selectbox(
        "Choose an aspect",
        options=aspect_summary["aspect"].tolist()
    )

    selected_summary = aspect_summary[
        aspect_summary["aspect"] == selected_aspect
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mentions",
        int(selected_summary["total_mentions"])
    )

    c2.metric(
        "Positive",
        f"{selected_summary['positive_pct']:.1f}%"
    )

    c3.metric(
        "Negative",
        f"{selected_summary['negative_pct']:.1f}%"
    )

    c4.metric(
        "Neutral",
        f"{selected_summary['neutral_pct']:.1f}%"
    )

    st.markdown("**Sentiment Breakdown**")

    sentiment_breakdown = pd.DataFrame({
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Percentage": [
            selected_summary["positive_pct"],
            selected_summary["negative_pct"],
            selected_summary["neutral_pct"]
        ]
    })

    st.bar_chart(
        sentiment_breakdown,
        x="Sentiment",
        y="Percentage"
    )

    st.divider()

    st.markdown("**Customer Reviews Mentioning This Aspect**")

    if aspect_details.empty:
        matching_reviews = pd.DataFrame()
    else:
        matching_reviews = aspect_details[
            aspect_details["aspect"] == selected_aspect
        ].copy()

    sentiment_filter = st.selectbox(
        "Filter by rating-based sentiment",
        ["All", "Positive", "Negative", "Neutral"],
        key="aspect_sentiment_filter"
    )

    if sentiment_filter != "All":
        matching_reviews = matching_reviews[
            matching_reviews["sentiment"] == sentiment_filter
        ]

    if matching_reviews.empty:

        st.info("No matching reviews found for this selection.")

    else:

        st.dataframe(
            matching_reviews[
                [
                    "rating",
                    "sentiment",
                    "matched_keywords",
                    "review_text"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download aspect reviews",
            data=matching_reviews.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_aspect.lower().replace(' ', '_')}_reviews.csv",
            mime="text/csv"
        )

    st.divider()

    st.markdown("**Complete Aspect Summary**")

    st.dataframe(
        aspect_summary.sort_values(
            "total_mentions",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 13. AI REPORT TAB
# =========================================================

with report_tab:

    st.subheader("AI-Powered Customer Feedback Report")

    st.write(
        "Generate a business report using the current dataset's "
        "rating distribution, aspect statistics and review examples."
    )

    if st.button(
        "✨ Generate AI Report",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Groq is analyzing your customer feedback..."):

                report = generate_report(
                    reviews,
                    aspect_summary
                )

                st.session_state["generated_report"] = report
                st.session_state["report_dataset_key"] = dataset_key

                report_path = REPORTS_DIR / "customer_feedback_report.md"

                report_path.write_text(
                    report,
                    encoding="utf-8"
                )

            st.success("Report generated successfully!")

        except Exception as error:
            st.error(f"Report generation failed: {error}")

    if (
        st.session_state.get("report_dataset_key") == dataset_key
        and st.session_state.get("generated_report")
    ):

        report = st.session_state["generated_report"]

        st.divider()

        st.markdown(report)

        st.download_button(
            "⬇️ Download AI Report",
            data=report,
            file_name="customer_feedback_report.md",
            mime="text/markdown",
            use_container_width=True
        )


# =========================================================
# 14. REVIEW DATA TAB
# =========================================================

with data_tab:

    st.subheader("Uploaded Review Dataset")

    st.write(
        "Preview and inspect the reviews currently being analyzed."
    )

    st.dataframe(
        reviews.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing up to 100 of {total_reviews:,} valid reviews."
    )

    st.download_button(
        "Download cleaned dataset",
        data=reviews.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_reviews.csv",
        mime="text/csv"
    )


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.caption(
    "CustomerFeedbackAnalyst | NLP + Aspect Analysis + Groq LLM"
)
