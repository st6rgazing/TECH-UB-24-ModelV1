"""
MISE — v2  Per-product XGBoost
Predicts daily quantity sold for each of the top-5 baking products.
Revenue is derived as predicted_qty × average unit price.

Anti-leakage guarantee: train/test split is strictly chronological
(earliest 70 % for training) and all lag features are shifted so
they can never see the target date.
"""

import pathlib

import holidays as hol_lib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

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

FEATURES = [
    "day_of_week",
    "month",
    "week_of_year",
    "is_weekend",
    "is_jour_ferie",
    "is_vacances",
    "is_first_half",
    "temp_c",
    "precip_mm",
    "is_raining",
    "lag_7",
    "rolling_4w",
]
TARGET = "qty"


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


# ── France calendar features ──────────────────────────────────────────────────

def _school_holiday_set() -> set:
    dates: set = set()
    for start, end in SCHOOL_HOLIDAYS_ZONE_C:
        for d in pd.date_range(start, end):
            dates.add(d.normalize())
    return dates


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add jour_ferie, vacances scolaires Zone C, week_of_year, is_first_half."""
    fr_hols   = hol_lib.France()
    school_hols = _school_holiday_set()

    df = df.copy()
    df["day_of_week"]   = df["date"].dt.dayofweek
    df["month"]         = df["date"].dt.month
    df["week_of_year"]  = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)
    df["is_jour_ferie"] = df["date"].apply(lambda d: d in fr_hols).astype(int)
    df["is_vacances"]   = df["date"].apply(lambda d: d in school_hols).astype(int)
    df["is_first_half"] = (df["date"].dt.day <= 15).astype(int)
    return df


def merge_weather(daily: pd.DataFrame, daily_wx: pd.DataFrame | None) -> pd.DataFrame:
    if daily_wx is None:
        daily["temp_c"]     = 12.0
        daily["precip_mm"]  = 0.0
        daily["is_raining"] = 0
        return daily
    df = daily.merge(daily_wx, on="date", how="left")
    df["temp_c"]    = df["temp_c"].fillna(df["temp_c"].mean())
    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    df["is_raining"]= df["is_raining"].fillna(0).astype(int)
    return df


# ── Lag features (leakage-safe) ───────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-product lag features, always looking at least 7 days into the past.
      lag_7      — qty exactly 7 days ago (same weekday last week)
      rolling_4w — 4-week rolling mean ending 7 days ago (28 observations)

    Rows where either feature is undefined (first ~35 days per product) are
    dropped so the model only trains on rows with full information.
    """
    parts = []
    for _, grp in df.groupby("article"):
        grp = grp.sort_values("date").copy()
        shifted        = grp["qty"].shift(7)
        grp["lag_7"]      = shifted
        grp["rolling_4w"] = shifted.rolling(28, min_periods=14).mean()
        parts.append(grp)
    df = pd.concat(parts).sort_values(["article", "date"]).reset_index(drop=True)
    df = df.dropna(subset=["lag_7", "rolling_4w"])
    return df


# ── Train / test split ────────────────────────────────────────────────────────

def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date so the test set is always in the future relative to train."""
    dates  = np.sort(df["date"].unique())
    cutoff = dates[int(len(dates) * TRAIN_FRAC)]
    train  = df[df["date"] < cutoff].copy()
    test   = df[df["date"] >= cutoff].copy()
    return train, test


# ── Model ─────────────────────────────────────────────────────────────────────

def fit_model(train: pd.DataFrame) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(train[FEATURES], train[TARGET])
    return model


def adj_r2(r2: float, n: int, k: int) -> float:
    """Adjusted R² penalising for number of features k."""
    if n <= k + 1:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model: XGBRegressor,
    train: pd.DataFrame,
    test: pd.DataFrame,
    avg_price: dict,
    article: str,
) -> dict:
    k = len(FEATURES)

    pred_train = model.predict(train[FEATURES])
    pred_test  = model.predict(test[FEATURES])

    r2_tr  = r2_score(train[TARGET], pred_train)
    r2_te  = r2_score(test[TARGET],  pred_test)
    rmse   = np.sqrt(mean_squared_error(test[TARGET], pred_test))
    mae    = mean_absolute_error(test[TARGET], pred_test)

    # Baseline: always predict the training mean
    baseline   = np.full(len(test), train[TARGET].mean())
    r2_base    = r2_score(test[TARGET], baseline)
    rmse_base  = np.sqrt(mean_squared_error(test[TARGET], baseline))

    price      = avg_price.get(article, 1.0)
    rev_pred   = float(pred_test.mean()) * price
    rev_true   = float(test[TARGET].mean()) * price

    return {
        "article":          article,
        "train_days":       len(train),
        "test_days":        len(test),
        "adj_r2_train":     adj_r2(r2_tr, len(train), k),
        "adj_r2_test":      adj_r2(r2_te, len(test),  k),
        "r2_baseline":      r2_base,
        "rmse_test":        rmse,
        "rmse_baseline":    rmse_base,
        "mae_test":         mae,
        "avg_pred_qty":     float(pred_test.mean()),
        "avg_true_qty":     float(test[TARGET].mean()),
        "avg_pred_rev_eur": rev_pred,
        "avg_true_rev_eur": rev_true,
        "unit_price_eur":   price,
    }
