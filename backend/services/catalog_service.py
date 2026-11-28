
import csv
import pandas as pd
from pathlib import Path


class CatalogService:

    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.products = {}

    def load_catalog(self):

        with open(
            self.csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)
            header = next(reader)

            rows = []

            for row in reader:

                # Recover product names containing extra commas
                if len(row) > len(header):
                    row = row[:len(header) - 1] + [
                        ",".join(row[len(header) - 1:])
                    ]

                if len(row) == len(header):
                    rows.append(row)

        df = pd.DataFrame(rows, columns=header)

        df["id"] = pd.to_numeric(
            df["id"], errors="coerce"
        )

        df = df.dropna(subset=["id"])
        df["id"] = df["id"].astype("int64").astype(str)

        for _, row in df.iterrows():

            product_id = row["id"]

            self.products[product_id] = {
                "id": product_id,
                "name": row.get("productDisplayName"),
                "category": row.get("masterCategory"),
                "subcategory": row.get("subCategory"),
                "article_type": row.get("articleType"),
                "color": row.get("baseColour"),
                "gender": row.get("gender"),
                "usage": row.get("usage"),
                "season": row.get("season")
            }

        print("Catalog loaded:", len(self.products))

    def get_product(self, product_id):
        return self.products.get(str(product_id))

    def get_products(self, product_ids):
        return [
            self.get_product(product_id)
            for product_id in product_ids
            if self.get_product(product_id) is not None
        ]
