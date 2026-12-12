"""
MISE — v2  Per-product XGBoost
Predicts daily quantity sold for each of the top-5 baking products.
Revenue is derived as predicted_qty × average unit price.

Anti-leakage guarantee: train/test split holds out whole calendar weeks
(random 30 %, balanced by month), and all lag features are shifted so
they can never see the target date.
"""

import pathlib

import holidays as hol_lib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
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
    ("2022-07-07", "2022-08-31"),
]

TRAIN_FRAC = 0.70

DOW_COLS = ["is_mon", "is_tue", "is_wed", "is_thu", "is_fri", "is_sat", "is_sun"]
MONTH_COLS = ["is_jan", "is_feb", "is_mar", "is_apr", "is_may", "is_jun",
              "is_jul", "is_aug", "is_sep", "is_oct", "is_nov", "is_dec"]

FEATURES = [
    *DOW_COLS,                # day of the week, one-hot
    *MONTH_COLS,              # month, one-hot
    "is_jour_ferie",
    "is_vacances",
    "temp_c",
    "precip_mm",
    "wow_change",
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
    for i, col in enumerate(DOW_COLS):
        df[col] = (df["day_of_week"] == i).astype(int)
    for i, col in enumerate(MONTH_COLS, start=1):
        df[col] = (df["month"] == i).astype(int)
    return df


def merge_weather(daily: pd.DataFrame, daily_wx: pd.DataFrame | None) -> pd.DataFrame:
    if daily_wx is None:
        daily["temp_c"]    = 12.0
        daily["precip_mm"] = 0.0
        return daily
    df = daily.merge(daily_wx, on="date", how="left")
    df["temp_c"]    = df["temp_c"].fillna(df["temp_c"].mean())
    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    return df


# ── Lag features (leakage-safe) ───────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-product lag features, always looking at least 7 days into the past.
      lag_7      — qty exactly 7 days ago (same weekday last week)
      rolling_4w — 4-week rolling mean ending 7 days ago (28 observations)
      wow_change — % change in sales from the week before to the latest
                   known week (the 7 days ending 7 days ago), as a fraction

    Rows where either feature is undefined (first ~35 days per product) are
    dropped so the model only trains on rows with full information.
    """
    parts = []
    for _, grp in df.groupby("article"):
        grp = grp.sort_values("date").copy()
        shifted        = grp["qty"].shift(7)
        grp["lag_7"]      = shifted
        grp["rolling_4w"] = shifted.rolling(28, min_periods=14).mean()
        last_week         = shifted.rolling(7).sum()
        week_before       = shifted.shift(7).rolling(7).sum()
        grp["wow_change"] = last_week / week_before - 1
        parts.append(grp)
    df = pd.concat(parts).sort_values(["article", "date"]).reset_index(drop=True)
    df = df.dropna(subset=["lag_7", "rolling_4w", "wow_change"])
    return df


# ── Train / test split ────────────────────────────────────────────────────────

def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date so the test set is always in the future relative to train."""
    train_dates, _ = train_test_split(np.sort(df["date"].unique()), train_size=TRAIN_FRAC, shuffle=False)
    is_train = df["date"].isin(train_dates)
    return df[is_train].copy(), df[~is_train].copy()


SPLIT_SEED = 42


def _random_weeks(dates: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Pick a random `frac` of the calendar weeks covering `dates`, month by month.

    Whole weeks, not single days: neighbouring days sell alike, so a random
    day split would let the model see the day before and after each test day.
    The weeks themselves are split, stratified by the month each starts in, so
    every month gives up its share of weeks and the result depends only on
    which weeks are present (the same for every product).
    """
    weeks  = pd.to_datetime(dates).to_period("W")
    unique = pd.PeriodIndex(np.unique(weeks))
    _, picked = train_test_split(unique, test_size=frac, stratify=unique.start_time.month, random_state=seed)
    return np.isin(weeks, picked)


def random_week_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random 30 % of calendar weeks as the test set, the same weeks for every product."""
    is_test = _random_weeks(df["date"].values, 1 - TRAIN_FRAC, SPLIT_SEED)
    return df[~is_test].copy(), df[is_test].copy()


# ── Model ─────────────────────────────────────────────────────────────────────

def fit_model(train: pd.DataFrame) -> XGBRegressor:
    # Hold out a random 20 % of training weeks for early stopping.
    is_val = _random_weeks(train["date"].values, 0.20, SPLIT_SEED + 1)
    tr     = train[~is_val]
    val    = train[is_val]

    model = XGBRegressor(
        n_estimators=1000,          # upper bound; early stopping finds the real number
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        early_stopping_rounds=30,
    )
    model.fit(
        tr[FEATURES], tr[TARGET],
        eval_set=[(val[FEATURES], val[TARGET])],
        verbose=False,
    )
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    daily, avg_price = load_daily(DATA_PATH)
    daily_wx         = load_daily_weather(WEATHER_PATH)
    df               = merge_weather(daily, daily_wx)
    df               = add_calendar_features(df)
    df               = add_lag_features(df)

    date_range = f"{df['date'].min().date()} → {df['date'].max().date()}"
    print(f"Dataset: {date_range}  |  {len(FEATURES)} features  |  70/30 random split by week\n")

    results = []
    for article in TOP_PRODUCTS:
        prod          = df[df["article"] == article]
        train, test   = random_week_split(prod)
        model         = fit_model(train)
        metrics       = evaluate(model, train, test, avg_price, article)
        results.append(metrics)
        trees = model.best_iteration + 1
        print(f"  {article:<26}  adj_R²(tr)={metrics['adj_r2_train']:.3f}  adj_R²(te)={metrics['adj_r2_test']:.3f}  trees={trees}")

    # ── Summary table ────────────────────────────────────────────────────────
    W = 26
    header = (
        f"\n{'Product':<{W}} {'AdjR²(tr)':>10} {'AdjR²(te)':>10} {'R²(base)':>10}"
        f" {'RMSE':>7} {'RMSEbase':>9} {'MAE':>7}"
        f" {'PredQty':>8} {'TrueQty':>8} {'PredRev€':>9} {'TrueRev€':>9}"
    )
    print("\n" + "═" * len(header.lstrip("\n")))
    print(header)
    print("─" * len(header.lstrip("\n")))
    for r in results:
        print(
            f"{r['article']:<{W}}"
            f" {r['adj_r2_train']:>10.3f}"
            f" {r['adj_r2_test']:>10.3f}"
            f" {r['r2_baseline']:>10.3f}"
            f" {r['rmse_test']:>7.1f}"
            f" {r['rmse_baseline']:>9.1f}"
            f" {r['mae_test']:>7.1f}"
            f" {r['avg_pred_qty']:>8.1f}"
            f" {r['avg_true_qty']:>8.1f}"
            f" {r['avg_pred_rev_eur']:>9.2f}"
            f" {r['avg_true_rev_eur']:>9.2f}"
        )
    print("═" * len(header.lstrip("\n")))
    print(f"\nRevenue = avg daily qty × avg unit price (€).  Baseline = train-mean predictor.")


if __name__ == "__main__":
    main()
