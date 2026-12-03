"""
MISE — v2  Per-product XGBoost
Predicts daily quantity sold for each of the top-5 baking products.
Revenue is derived as predicted_qty × average unit price.

Anti-leakage guarantee: train/test split is strictly chronological
(earliest 70 % for training) and all lag features are shifted so
they can never see the target date.
"""

import pathlib

import numpy as np
import pandas as pd

DATA_PATH    = pathlib.Path(__file__).parent / "bakery_sales.csv"
WEATHER_PATH = pathlib.Path(__file__).parent / "weather_paris.csv"

TOP_PRODUCTS = [
    "TRADITIONAL BAGUETTE",
    "CROISSANT",
    "PAIN AU CHOCOLAT",
    "BANETTE",
    "BAGUETTE",
]

# Paris Zone C school holidays (Ministry of Education calendar, 2021-2022)
SCHOOL_HOLIDAYS_ZONE_C = [
    ("2021-02-13", "2021-03-01"),
    ("2021-04-10", "2021-04-26"),
    ("2021-07-07", "2021-08-31"),
    ("2021-10-23", "2021-11-08"),
    ("2021-12-18", "2022-01-03"),
    ("2022-02-19", "2022-03-06"),
    ("2022-04-23", "2022-05-08"),
    ("2022-07-07", "2022-09-30"),
]

TRAIN_FRAC = 0.70


# ── Data loading ─────────────────────────────────────────────────────────────

def _parse_price(s: str) -> float:
    return float(str(s).replace("\xa0", "").replace(" ", "").replace("€", "").replace(",", ".").strip())


def load_daily(data_path: pathlib.Path) -> tuple[pd.DataFrame, dict]:
    """Return (daily_qty_per_product, avg_unit_price_per_product)."""
    df = pd.read_csv(data_path)
    df["date"]       = pd.to_datetime(df["date"])
    df["unit_price"] = df["unit_price"].apply(_parse_price)

    avg_price = (
        df[df["article"].isin(TOP_PRODUCTS)]
        .groupby("article")["unit_price"]
        .mean()
        .to_dict()
    )

    daily = (
        df[df["article"].isin(TOP_PRODUCTS)]
        .groupby(["date", "article"])["Quantity"]
        .sum()
        .reset_index()
        .rename(columns={"Quantity": "qty"})
    )
    return daily, avg_price


# ── Weather ───────────────────────────────────────────────────────────────────

def load_daily_weather(weather_path: pathlib.Path) -> pd.DataFrame | None:
    """Aggregate hourly weather to daily mean temp and total precip."""
    if not weather_path.exists():
        return None
    wx = pd.read_csv(weather_path, parse_dates=["datetime"])
    wx["date"] = wx["datetime"].dt.normalize()
    daily_wx = (
        wx.groupby("date")
        .agg(temp_c=("temp_c", "mean"), precip_mm=("precip_mm", "sum"))
        .reset_index()
    )
    daily_wx["is_raining"] = (daily_wx["precip_mm"] > 0.5).astype(int)
    return daily_wx
