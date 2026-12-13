"""Load the Olist CSVs and join them into one order-item level table."""

import pandas as pd

from .config import RAW_DIR

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_raw(raw_dir=RAW_DIR) -> dict:
    """Read the six CSVs the project needs. Raises a clear error if any are missing."""
    missing = [f for f in FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files in {raw_dir}: {missing}. Download the Olist dataset from "
            "Kaggle (olistbr/brazilian-ecommerce) and unzip it into data/raw/."
        )
    # utf-8-sig strips the byte-order mark that some Olist files carry in the header
    dfs = {k: pd.read_csv(raw_dir / f, encoding="utf-8-sig") for k, f in FILES.items()}
    for c in DATE_COLS:
        dfs["orders"][c] = pd.to_datetime(dfs["orders"][c], errors="coerce")
    return dfs


def build_order_items(dfs: dict) -> pd.DataFrame:
    """One row per order item, with order dates, category, seller location and review."""
    orders, items = dfs["orders"], dfs["items"]

    products = dfs["products"][["product_id", "product_category_name"]].merge(
        dfs["translation"], on="product_category_name", how="left"
    )
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )

    # Some orders have more than one review: keep the average score per order
    reviews = dfs["reviews"].groupby("order_id", as_index=False)["review_score"].mean()

    df = (
        items.merge(orders, on="order_id", how="left")
        .merge(products[["product_id", "category"]], on="product_id", how="left")
        .merge(
            dfs["sellers"][["seller_id", "seller_city", "seller_state"]],
            on="seller_id",
            how="left",
        )
        .merge(reviews, on="order_id", how="left")
    )
    df["category"] = df["category"].fillna("unknown")
    df["quarter"] = df["order_purchase_timestamp"].dt.to_period("Q")
    df["is_canceled"] = df["order_status"].isin(["canceled", "unavailable"])
    delivered = df["order_delivered_customer_date"].notna()
    df["is_late"] = (
        (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"])
        .astype(float)
        .where(delivered)
    )  # NaN when not delivered, so it's excluded from the late rate
    return df


def data_quality_report(dfs: dict) -> pd.DataFrame:
    """Rows, columns, duplicate rows and % missing per raw table."""
    rows = []
    for name, d in dfs.items():
        rows.append(
            {
                "table": name,
                "rows": len(d),
                "cols": d.shape[1],
                "duplicate_rows": int(d.duplicated().sum()),
                "pct_cells_missing": round(100 * d.isna().mean().mean(), 2),
            }
        )
    return pd.DataFrame(rows)
