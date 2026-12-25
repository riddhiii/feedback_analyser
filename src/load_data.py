
import pandas as pd
from pathlib import Path

url = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/resolve/"
    "758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a/"
    "raw_review_Electronics/full-00000-of-00034.parquet"
)

print("Loading Amazon reviews...")

df = pd.read_parquet(url)

df = df[["parent_asin", "rating", "title", "text"]]

df = df.rename(columns={
    "parent_asin": "product_id",
    "text": "review_text"
})

df = df.head(2000)

Path("data").mkdir(exist_ok=True)

df.to_csv("data/reviews_raw.csv", index=False)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 reviews:")
print(df.head())
