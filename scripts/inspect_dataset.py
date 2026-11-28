
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/fashion")

csv_path = DATA_DIR / "styles.csv"
image_dir = DATA_DIR / "images"

print("Checking dataset...")

if not csv_path.exists():
    raise FileNotFoundError("styles.csv not found!")

if not image_dir.exists():
    raise FileNotFoundError("images directory not found!")

import csv

with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    header = next(reader)

    rows = []
    malformed_rows = 0

    for row in reader:
        if len(row) > len(header):
            malformed_rows += 1
            row = row[:len(header) - 1] + [
                ",".join(row[len(header) - 1:])
            ]

        if len(row) == len(header):
            rows.append(row)

df = pd.DataFrame(rows, columns=header)

print("Recovered malformed rows:", malformed_rows)

# Clean product IDs
df["id"] = pd.to_numeric(df["id"], errors="coerce")
df = df.dropna(subset=["id"])
df["id"] = df["id"].astype("int64").astype(str)

# Check image availability
image_ids = {
    path.stem for path in image_dir.glob("*")
    if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
}

df["image_exists"] = df["id"].isin(image_ids)

print("\n========== DATASET REPORT ==========")

print("Total products in CSV:", len(df))
print("Available images:", len(image_ids))
print("Matching images:", df["image_exists"].sum())
print("Missing images:", (~df["image_exists"]).sum())

print("\nProduct categories:")
print(df["masterCategory"].value_counts())

print("\nArticle types:")
print(df["articleType"].value_counts().head(10))

print("\nSample products:")
print(
    df[
        ["id", "productDisplayName", "masterCategory", "baseColour"]
    ].head()
)

print("\n====================================")
