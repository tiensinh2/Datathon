#!/usr/bin/env python3
"""
Batch 2 -- Cheap variants on the current best single-table recursive baseline.

Applies the AUDIT_REPORT.md fixes (1) rolling 6-fold CV, (2) promo handling
(none / real / recurring), and (5) Tet feature engineering (original / smooth /
with_year_intensity) as variant axes. Variant ranking is now done by MEDIAN
composite MAE across rolling folds (audit F8) instead of mean of two folds.

Variants:
  Original axis:
    1. full_raw                : current best-style baseline
    2. recent_2019_raw         : train only recent examples from 2019 onward
    3. recent_2018_raw         : train only recent examples from 2018 onward
    4. time_decay_hl730_raw    : full train with exponential time-decay sample weights
    5. time_decay_hl365_raw    : stronger time-decay sample weights
    6. full_log1p              : log1p target, expm1 reconstruction
    7. recent_2019_log1p       : recent-only + log1p target
    8. long_lag_only_raw       : drop short lags that become synthetic quickly in 548-step recursion
    9. mid_long_lag_raw        : milder short-lag removal
   10. no_tet_raw              : drop Tet features
   11. no_promo_raw            : drop promo features (legacy use_promo=False)
  Audit-driven axis (fixes #2 and #5):
   12. promo_drop_raw          : explicitly drop max_discount/discount_lag_* (audit F1)
   13. promo_recurring_raw     : project RECURRING_PROMOS calendar into train+test (audit F1 option 2)
   14. tet_smooth_raw          : replace is_pre_tet_rush with smooth exp(-days/14) decay (audit F2)
   15. tet_year_intensity_raw  : add tet_year_idx feature (audit F2)
   16. combined_recurring_smooth_raw : promo=recurring + tet=smooth (compound)

Outputs:
- fold-by-fold metrics CSV
- one submission per variant
- a manifest ranking variants by median composite MAE

Usage:
    python batch2_best_variants.py \
        --data-dir data/raw \
        --out-dir outputs/batch2_variants

    # Opt-in to legacy 2-fold CV for back-compat:
    python batch2_best_variants.py --cv-mode 2fold

Optional:
    python batch2_best_variants.py --variants full_raw promo_drop_raw promo_recurring_raw
"""

import argparse
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DEFAULT_LAGS = [1, 2, 5, 7, 14, 28, 30, 60, 90, 180, 364]
MID_LONG_LAGS = [14, 28, 30, 60, 90, 180, 364]
LONG_ONLY_LAGS = [30, 60, 90, 180, 364]
ROLLING_WINDOWS = [7, 14, 30, 60, 90]
BURN_IN_DAYS = 364

TET_DATES = pd.to_datetime([
    "2012-01-23", "2013-02-10", "2014-01-31", "2015-02-19",
    "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05",
    "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22",
    "2024-02-10", "2025-01-29", "2026-02-17",
])

# Recurring annual promo calendar inferred from promotions.csv, projected so that
# train and test see a CONSISTENT max_discount feature (audit F1 fix).
RECURRING_PROMOS = [
    # name, start_mmdd, end_mmdd, discount_pct, frequency
    ("spring_sale",   "03-18", "04-17", 12.0, "annual"),
    ("midyear_sale",  "06-23", "07-22", 18.0, "annual"),
    ("fall_launch",   "08-30", "10-01", 10.0, "annual"),
    ("yearend_sale",  "11-18", "01-02", 20.0, "annual"),
    ("urban_blowout", "07-30", "09-02", 50.0, "odd"),
    ("rural_special", "01-30", "03-01", 15.0, "odd"),
]


@dataclass
class VariantConfig:
    name: str
    lag_windows: List[int]
    target_transform: str = "raw"      # raw | log1p
    train_start: Optional[str] = None  # e.g. 2019-01-01; training rows before this are filtered out
    decay_halflife_days: Optional[float] = None
    use_promo: bool = True             # legacy; superseded by promo_mode=="none"
    use_tet: bool = True               # legacy; superseded by tet_mode=="none"
    # AUDIT axis -- promo handling (fix #2):
    #   real      : use promotions.csv (default; matches notebook; suffers train/test shift)
    #   none      : drop max_discount/discount_lag_* entirely
    #   recurring : project RECURRING_PROMOS into train+test for a consistent feature
    promo_mode: str = "real"
    # AUDIT axis -- Tet handling (fix #5):
    #   original            : days_to_tet (clipped) + binary is_pre_tet_rush
    #   smooth              : drop binary; replace with smooth exp(-days_to_tet/14) decay
    #   with_year_intensity : original + tet_year_idx (year-of-tet identity for regime decoupling)
    #   none                : drop Tet features altogether
    tet_mode: str = "original"
    # COGS ratio method:
    #   single     : scalar last-365 median (baseline)
    #   blend_70_30: 70% last-365 median + 30% monthly median
    #   blend_50_50: 50% last-365 median + 50% monthly median
    #   monthly    : pure monthly median from last 730 days
    cogs_ratio_mode: str = "single"


def get_variants() -> Dict[str, VariantConfig]:
    return {
        # ----- Original variant axis -----
        "full_raw": VariantConfig(
            name="full_raw", lag_windows=DEFAULT_LAGS, target_transform="raw"
        ),
        "recent_2019_raw": VariantConfig(
            name="recent_2019_raw", lag_windows=DEFAULT_LAGS, target_transform="raw", train_start="2019-01-01"
        ),
        "recent_2018_raw": VariantConfig(
            name="recent_2018_raw", lag_windows=DEFAULT_LAGS, target_transform="raw", train_start="2018-01-01"
        ),
        "time_decay_hl730_raw": VariantConfig(
            name="time_decay_hl730_raw", lag_windows=DEFAULT_LAGS, target_transform="raw", decay_halflife_days=730.0
        ),
        "time_decay_hl365_raw": VariantConfig(
            name="time_decay_hl365_raw", lag_windows=DEFAULT_LAGS, target_transform="raw", decay_halflife_days=365.0
        ),
        "full_log1p": VariantConfig(
            name="full_log1p", lag_windows=DEFAULT_LAGS, target_transform="log1p"
        ),
        "recent_2019_log1p": VariantConfig(
            name="recent_2019_log1p", lag_windows=DEFAULT_LAGS, target_transform="log1p", train_start="2019-01-01"
        ),
        "long_lag_only_raw": VariantConfig(
            name="long_lag_only_raw", lag_windows=LONG_ONLY_LAGS, target_transform="raw"
        ),
        "mid_long_lag_raw": VariantConfig(
            name="mid_long_lag_raw", lag_windows=MID_LONG_LAGS, target_transform="raw"
        ),
        "no_tet_raw": VariantConfig(
            name="no_tet_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            use_tet=False, tet_mode="none",
        ),
        "no_promo_raw": VariantConfig(
            name="no_promo_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            use_promo=False, promo_mode="none",
        ),
        # ----- AUDIT-driven variants -----
        # Fix #2 -- promo handling.
        "promo_drop_raw": VariantConfig(
            name="promo_drop_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            promo_mode="none",
        ),
        "promo_recurring_raw": VariantConfig(
            name="promo_recurring_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            promo_mode="recurring",
        ),
        # Fix #5 -- Tet engineering.
        "tet_smooth_raw": VariantConfig(
            name="tet_smooth_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            tet_mode="smooth",
        ),
        "tet_year_intensity_raw": VariantConfig(
            name="tet_year_intensity_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            tet_mode="with_year_intensity",
        ),
        # Compound (recommended candidate per audit).
        "combined_recurring_smooth_raw": VariantConfig(
            name="combined_recurring_smooth_raw", lag_windows=DEFAULT_LAGS, target_transform="raw",
            promo_mode="recurring", tet_mode="smooth",
        ),
        # ----- COGS ratio variants (keep Revenue model identical to full_raw) -----
        "ratio_blend_70_30": VariantConfig(
            name="ratio_blend_70_30", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_70_30",
        ),
        "ratio_blend_50_50": VariantConfig(
            name="ratio_blend_50_50", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_50_50",
        ),
        "ratio_monthly": VariantConfig(
            name="ratio_monthly", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="monthly",
        ),
        "ratio_blend_40_60": VariantConfig(
            name="ratio_blend_40_60", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_40_60",
        ),
        "ratio_blend_30_70": VariantConfig(
            name="ratio_blend_30_70", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_30_70",
        ),
        "ratio_blend_20_80": VariantConfig(
            name="ratio_blend_20_80", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_20_80",
        ),
    }


def resolve_data_dir(arg_data_dir: Optional[str]) -> Path:
    candidates = []
    if arg_data_dir:
        candidates.append(Path(arg_data_dir))
    env_dir = os.environ.get("DATATHON_DATA_DIR") or os.environ.get("DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("data/raw"),
        Path("/kaggle/input/competitions/datathon-2026-round-1"),
        Path("/kaggle/input/datathon-2026-round-1"),
    ])
    for p in candidates:
        if (p / "sales.csv").exists() and (p / "sample_submission.csv").exists():
            return p
    raise FileNotFoundError("Could not locate data directory containing sales.csv and sample_submission.csv")


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    train = pd.read_csv(data_dir / "sales.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    test_raw = pd.read_csv(data_dir / "sample_submission.csv", parse_dates=["Date"])
    test = test_raw.copy()
    test["__orig_order"] = np.arange(len(test))
    test = test.sort_values("Date").reset_index(drop=True)

    expected_days = (train["Date"].max() - train["Date"].min()).days + 1
    if expected_days != len(train):
        raise ValueError(f"sales.csv is not continuous daily data: expected {expected_days}, got {len(train)}")
    if test["Date"].nunique() != len(test):
        raise ValueError("sample_submission.csv contains duplicate dates; this script assumes daily unique dates")

    horizon = len(test)
    print("Data:")
    print(f"  Train: {len(train):,} rows, {train['Date'].min().date()} -> {train['Date'].max().date()}")
    print(f"  Test:  {len(test):,} rows, {test['Date'].min().date()} -> {test['Date'].max().date()}")
    print(f"  Horizon: {horizon} days")
    return train, test, horizon


def load_real_promo_dict(data_dir: Path) -> Dict[pd.Timestamp, float]:
    promo_path = data_dir / "promotions.csv"
    if not promo_path.exists():
        print("promotions.csv not found; real promo features will be zero.")
        return {}
    promos = pd.read_csv(promo_path, parse_dates=["start_date", "end_date"])
    rows = []
    for _, r in promos.iterrows():
        if pd.isna(r.get("start_date")) or pd.isna(r.get("end_date")):
            continue
        discount = r.get("discount_value", 0.0)
        for d in pd.date_range(r["start_date"], r["end_date"], freq="D"):
            rows.append({"Date": pd.Timestamp(d), "discount": float(discount)})
    if not rows:
        return {}
    daily = pd.DataFrame(rows)
    return daily.groupby("Date")["discount"].max().to_dict()


# Backwards-compatible alias used by external callers.
load_promo_dict = load_real_promo_dict


def build_recurring_promo_dict(start: pd.Timestamp, end: pd.Timestamp) -> Dict[pd.Timestamp, float]:
    """Project RECURRING_PROMOS into [start, end] inclusive."""
    out: Dict[pd.Timestamp, float] = {}
    for name, sd, ed, disc, freq in RECURRING_PROMOS:
        for year in range(start.year - 1, end.year + 2):
            if freq == "odd" and year % 2 == 0:
                continue
            try:
                s = pd.Timestamp(f"{year}-{sd}")
                e = pd.Timestamp(f"{year + 1}-{ed}") if ed < sd else pd.Timestamp(f"{year}-{ed}")
            except Exception:
                continue
            for d in pd.date_range(s, e, freq="D"):
                if start <= d <= end:
                    out[d] = max(out.get(d, 0.0), float(disc))
    return out


def resolve_promo_dict(
    cfg: "VariantConfig",
    real_promo_dict: Dict[pd.Timestamp, float],
    span: Tuple[pd.Timestamp, pd.Timestamp],
) -> Dict[pd.Timestamp, float]:
    mode = cfg.promo_mode if cfg.use_promo else "none"
    if mode == "none":
        return {}
    if mode == "real":
        return real_promo_dict
    if mode == "recurring":
        return build_recurring_promo_dict(span[0], span[1])
    raise ValueError(f"Unknown promo_mode={cfg.promo_mode}")


def days_to_tet_nonnegative(d: pd.Timestamp) -> int:
    future = [(tet - d).days for tet in TET_DATES if (tet - d).days >= 0]
    if not future:
        return 999
    return int(min(future))


def tet_year_index(d: pd.Timestamp) -> int:
    """Index of the next Tet starting from 2012=0; useful as a regime feature."""
    for i, tet in enumerate(TET_DATES):
        if (tet - d).days >= 0:
            return int(i)
    return int(len(TET_DATES) - 1)


def add_calendar_features(df: pd.DataFrame, promo_dict: Dict[pd.Timestamp, float], cfg: "VariantConfig") -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["Date"].dt.month
    df["quarter"] = df["Date"].dt.quarter
    df["day"] = df["Date"].dt.day
    df["dayofweek"] = df["Date"].dt.dayofweek
    df["dayofyear"] = df["Date"].dt.dayofyear
    df["is_month_start"] = df["Date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["Date"].dt.is_month_end.astype(int)
    df["weekofyear"] = df["Date"].dt.isocalendar().week.astype(int)

    tet_mode = cfg.tet_mode if cfg.use_tet else "none"
    if tet_mode in ("original", "smooth", "with_year_intensity"):
        df["days_to_tet"] = df["Date"].apply(days_to_tet_nonnegative).clip(upper=60)
    if tet_mode in ("original", "with_year_intensity"):
        df["is_pre_tet_rush"] = ((df["days_to_tet"] > 0) & (df["days_to_tet"] <= 21)).astype(int)
    if tet_mode == "smooth":
        # Drop the binary; replace with a smooth decay so the model can learn the shape.
        df["tet_proximity"] = np.exp(-df["days_to_tet"].astype(float) / 14.0)
    if tet_mode == "with_year_intensity":
        df["tet_year_idx"] = df["Date"].apply(tet_year_index).astype(int)

    if cfg.use_promo and cfg.promo_mode != "none":
        df["max_discount"] = df["Date"].map(promo_dict).fillna(0.0).astype(float)
    return df


def transform_y(y: np.ndarray, transform: str) -> np.ndarray:
    if transform == "raw":
        return y.astype(float)
    if transform == "log1p":
        return np.log1p(np.maximum(y.astype(float), 0.0))
    raise ValueError(f"Unknown target_transform={transform}")


def inverse_pred(pred: np.ndarray, transform: str) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    if transform == "raw":
        return np.maximum(pred, 0.0)
    if transform == "log1p":
        return np.maximum(np.expm1(pred), 0.0)
    raise ValueError(f"Unknown target_transform={transform}")


def prepare_train_features_vectorized(
    train_df: pd.DataFrame,
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
    burnin: int = BURN_IN_DAYS,
) -> Tuple[pd.DataFrame, np.ndarray, List[str], pd.Series, Optional[np.ndarray]]:
    df = train_df[["Date", "Revenue"]].copy()
    df = add_calendar_features(df, promo_dict=promo_dict, cfg=cfg)
    shifted_rev = df["Revenue"].shift(1)

    for lag in cfg.lag_windows:
        df[f"lag_{lag}"] = df["Revenue"].shift(lag)

    if cfg.use_promo and cfg.promo_mode != "none":
        df["discount_lag_1"] = df["max_discount"].shift(1).fillna(0.0)
        df["discount_lag_7"] = df["max_discount"].shift(7).fillna(0.0)

    for win in ROLLING_WINDOWS:
        df[f"roll_mean_{win}"] = shifted_rev.rolling(window=win).mean()
        df[f"roll_std_{win}"] = shifted_rev.rolling(window=win).std(ddof=1)
        df[f"roll_min_{win}"] = shifted_rev.rolling(window=win).min()
        df[f"roll_max_{win}"] = shifted_rev.rolling(window=win).max()
        df[f"roll_median_{win}"] = shifted_rev.rolling(window=win).median()

    df["expanding_mean"] = shifted_rev.expanding().mean()
    df["expanding_std"] = shifted_rev.expanding().std(ddof=1)

    mean_7 = shifted_rev.rolling(window=7).mean()
    mean_30 = shifted_rev.rolling(window=30).mean()
    mean_90 = shifted_rev.rolling(window=90).mean()
    df["mean_7_minus_mean_30"] = mean_7 - mean_30
    df["mean_7_over_mean_30"] = mean_7 / (mean_30 + 1e-6)
    df["mean_30_over_mean_90"] = mean_30 / (mean_90 + 1e-6)
    df["volatility_ratio"] = shifted_rev.rolling(window=30).std(ddof=1) / (mean_30 + 1e-6)

    revenue_positive = (df["Revenue"] > 0).astype(int)
    df["count_positive_7"] = revenue_positive.shift(1).rolling(window=7).sum()
    df["count_positive_30"] = revenue_positive.shift(1).rolling(window=30).sum()

    def days_since_nonzero_col(rev_series: pd.Series) -> List[float]:
        result: List[float] = [np.nan]
        last_seen: Optional[int] = 0 if rev_series.iloc[0] > 0 else None
        for i in range(1, len(rev_series)):
            if last_seen is None:
                result.append(np.nan)
            else:
                result.append(float(i - last_seen))
            if rev_series.iloc[i] > 0:
                last_seen = i
        return result

    df["days_since_nonzero"] = days_since_nonzero_col(df["Revenue"])

    # Expanding seasonal averages; intentionally matches the best notebook style.
    avg_dow = []
    avg_month = []
    for i in range(len(df)):
        if i == 0:
            avg_dow.append(np.nan)
            avg_month.append(np.nan)
            continue
        past = df.iloc[:i]
        cur_dow = df.iloc[i]["dayofweek"]
        cur_month = df.iloc[i]["month"]
        m1 = past["dayofweek"] == cur_dow
        m2 = past["month"] == cur_month
        avg_dow.append(past.loc[m1, "Revenue"].mean() if m1.any() else np.nan)
        avg_month.append(past.loc[m2, "Revenue"].mean() if m2.any() else np.nan)
    df["avg_revenue_by_dayofweek"] = avg_dow
    df["avg_revenue_by_month"] = avg_month

    df = df.iloc[burnin:].reset_index(drop=True)
    if cfg.train_start is not None:
        start = pd.Timestamp(cfg.train_start)
        df = df[df["Date"] >= start].reset_index(drop=True)

    feature_names = [c for c in df.columns if c not in ["Date", "Revenue"]]
    X_df = df[feature_names]
    y_raw = df["Revenue"].values.astype(float)
    y = transform_y(y_raw, cfg.target_transform)
    dates = df["Date"].copy()

    sample_weight = None
    if cfg.decay_halflife_days is not None:
        max_date = dates.max()
        age_days = (max_date - dates).dt.days.astype(float).values
        sample_weight = np.power(0.5, age_days / cfg.decay_halflife_days)
        sample_weight = sample_weight / np.mean(sample_weight)

    return X_df, y, feature_names, dates, sample_weight


def engineer_features_for_row(
    history_df: pd.DataFrame,
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
) -> pd.DataFrame:
    df = history_df.copy()
    df = add_calendar_features(df, promo_dict=promo_dict, cfg=cfg)
    idx = len(df) - 1

    for lag in cfg.lag_windows:
        df.loc[idx, f"lag_{lag}"] = df.loc[idx - lag, "Revenue"] if idx >= lag else np.nan

    for win in ROLLING_WINDOWS:
        if idx >= win:
            past = df.loc[max(0, idx - win):idx - 1, "Revenue"].values
            df.loc[idx, f"roll_mean_{win}"] = past.mean()
            df.loc[idx, f"roll_std_{win}"] = np.std(past, ddof=1) if len(past) > 1 else np.nan
            df.loc[idx, f"roll_min_{win}"] = past.min()
            df.loc[idx, f"roll_max_{win}"] = past.max()
            df.loc[idx, f"roll_median_{win}"] = np.median(past)
        else:
            for s in ["mean", "std", "min", "max", "median"]:
                df.loc[idx, f"roll_{s}_{win}"] = np.nan

    past_all = df.loc[0:idx - 1, "Revenue"].values
    df.loc[idx, "expanding_mean"] = past_all.mean() if len(past_all) > 0 else np.nan
    df.loc[idx, "expanding_std"] = np.std(past_all, ddof=1) if len(past_all) > 1 else np.nan

    m7 = df.loc[max(0, idx - 7):idx - 1, "Revenue"].mean() if idx >= 7 else np.nan
    m30 = df.loc[max(0, idx - 30):idx - 1, "Revenue"].mean() if idx >= 30 else np.nan
    m90 = df.loc[max(0, idx - 90):idx - 1, "Revenue"].mean() if idx >= 90 else np.nan

    if cfg.use_promo and cfg.promo_mode != "none":
        df.loc[idx, "discount_lag_1"] = df.loc[idx - 1, "max_discount"] if idx >= 1 else 0.0
        df.loc[idx, "discount_lag_7"] = df.loc[idx - 7, "max_discount"] if idx >= 7 else 0.0

    df.loc[idx, "mean_7_minus_mean_30"] = m7 - m30 if not (np.isnan(m7) or np.isnan(m30)) else np.nan
    df.loc[idx, "mean_7_over_mean_30"] = m7 / (m30 + 1e-6) if not (np.isnan(m7) or np.isnan(m30)) else np.nan
    df.loc[idx, "mean_30_over_mean_90"] = m30 / (m90 + 1e-6) if not (np.isnan(m30) or np.isnan(m90)) else np.nan

    if idx >= 30:
        past_30 = df.loc[max(0, idx - 30):idx - 1, "Revenue"].values
        vol_30 = np.std(past_30, ddof=1) if len(past_30) > 1 else np.nan
        df.loc[idx, "volatility_ratio"] = vol_30 / (m30 + 1e-6) if not np.isnan(vol_30) else np.nan
    else:
        df.loc[idx, "volatility_ratio"] = np.nan

    df.loc[idx, "count_positive_7"] = (df.loc[max(0, idx - 7):idx - 1, "Revenue"].values > 0).sum() if idx >= 7 else np.nan
    df.loc[idx, "count_positive_30"] = (df.loc[max(0, idx - 30):idx - 1, "Revenue"].values > 0).sum() if idx >= 30 else np.nan

    if idx > 0:
        last_pos = None
        for j in range(idx - 1, -1, -1):
            if df.loc[j, "Revenue"] > 0:
                last_pos = j
                break
        df.loc[idx, "days_since_nonzero"] = idx - last_pos if last_pos is not None else np.nan
    else:
        df.loc[idx, "days_since_nonzero"] = np.nan

    cur_dow = df.loc[idx, "dayofweek"]
    cur_month = df.loc[idx, "month"]
    mask_dow = df.loc[0:idx - 1, "dayofweek"] == cur_dow
    mask_month = df.loc[0:idx - 1, "month"] == cur_month
    df.loc[idx, "avg_revenue_by_dayofweek"] = df.loc[0:idx - 1].loc[mask_dow, "Revenue"].mean() if mask_dow.any() else np.nan
    df.loc[idx, "avg_revenue_by_month"] = df.loc[0:idx - 1].loc[mask_month, "Revenue"].mean() if mask_month.any() else np.nan

    return df


def train_model(X_df: pd.DataFrame, y: np.ndarray, sample_weight: Optional[np.ndarray]) -> object:
    if HAS_LGBM:
        model = lgb.LGBMRegressor(
            objective="regression",
            metric="mae",
            learning_rate=0.05,
            num_leaves=31,
            n_estimators=300,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    else:
        model = GradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            n_estimators=300,
            random_state=RANDOM_STATE,
        )
    model.fit(X_df, y, sample_weight=sample_weight)
    return model


def cogs_ratio_from_train(train_df: pd.DataFrame) -> float:
    tail = train_df.tail(365).copy()
    valid = (tail["Revenue"] > 0) & (tail["COGS"] >= 0)
    if valid.sum() == 0:
        return float((train_df["COGS"] / (train_df["Revenue"] + 1e-6)).median())
    return float((tail.loc[valid, "COGS"] / tail.loc[valid, "Revenue"]).median())


def cogs_ratio_monthly_blend(train_df: pd.DataFrame, dates, blend_w: float = 0.70) -> np.ndarray:
    """Return per-date COGS/Revenue ratios using a blend of recent-365 median
    and monthly medians from the last 730 days (same logic as batch10 blend_last365_month2y_70_30)."""
    hist = train_df[["Date", "Revenue", "COGS"]].copy()
    hist["ratio"] = hist["COGS"] / hist["Revenue"].clip(lower=1)
    recent365 = hist.tail(365)["ratio"].median()
    recent730 = hist.tail(730).copy()
    month_map = recent730.groupby(recent730["Date"].dt.month)["ratio"].median().to_dict()
    global_med = hist["ratio"].median()
    if pd.isna(recent365):
        recent365 = global_med
    ratios = []
    for d in pd.to_datetime(dates):
        mratio = month_map.get(d.month, global_med)
        if pd.isna(mratio):
            mratio = global_med
        ratios.append(blend_w * recent365 + (1.0 - blend_w) * mratio)
    return np.array(ratios, dtype=float)


def cogs_ratio_pure_monthly(train_df: pd.DataFrame, dates) -> np.ndarray:
    """Return per-date COGS/Revenue ratios using pure monthly medians from last 730 days."""
    hist = train_df[["Date", "Revenue", "COGS"]].copy()
    hist["ratio"] = hist["COGS"] / hist["Revenue"].clip(lower=1)
    recent730 = hist.tail(730).copy()
    month_map = recent730.groupby(recent730["Date"].dt.month)["ratio"].median().to_dict()
    global_med = hist["ratio"].median()
    return np.array([month_map.get(pd.Timestamp(d).month, global_med) for d in dates], dtype=float)


def make_cogs_prediction(train_df: pd.DataFrame, rev_pred: np.ndarray, dates, method: str) -> np.ndarray:
    """Dispatch COGS prediction by method name."""
    if method == "single":
        ratio = cogs_ratio_from_train(train_df)
        return rev_pred * ratio
    elif method == "blend_70_30":
        ratios = cogs_ratio_monthly_blend(train_df, dates, blend_w=0.70)
        return rev_pred * ratios
    elif method == "blend_50_50":
        ratios = cogs_ratio_monthly_blend(train_df, dates, blend_w=0.50)
        return rev_pred * ratios
    elif method == "blend_40_60":
        ratios = cogs_ratio_monthly_blend(train_df, dates, blend_w=0.40)
        return rev_pred * ratios
    elif method == "blend_30_70":
        ratios = cogs_ratio_monthly_blend(train_df, dates, blend_w=0.30)
        return rev_pred * ratios
    elif method == "blend_20_80":
        ratios = cogs_ratio_monthly_blend(train_df, dates, blend_w=0.20)
        return rev_pred * ratios
    elif method == "monthly":
        ratios = cogs_ratio_pure_monthly(train_df, dates)
        return rev_pred * ratios
    else:
        raise ValueError(f"Unknown cogs_ratio_mode: {method}")


def recursive_predict(
    train_df: pd.DataFrame,
    future_dates: pd.Series,
    model: object,
    feature_names: List[str],
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
) -> np.ndarray:
    history = train_df[["Date", "Revenue"]].copy()
    preds: List[float] = []
    for step, dt in enumerate(future_dates):
        history = pd.concat([history, pd.DataFrame({"Date": [pd.Timestamp(dt)], "Revenue": [np.nan]})], ignore_index=True)
        history = engineer_features_for_row(history, cfg, promo_dict)
        raw_pred = model.predict(history.iloc[-1:][feature_names])[0]
        pred = float(inverse_pred(np.array([raw_pred]), cfg.target_transform)[0])
        preds.append(pred)
        history.loc[len(history) - 1, "Revenue"] = pred
        if (step + 1) % 100 == 0:
            print(f"      step {step + 1}/{len(future_dates)}")
    return np.array(preds)


def make_folds_2(train_df: pd.DataFrame, horizon: int) -> List[dict]:
    """Legacy: two non-overlapping `horizon`-length folds (matches notebook)."""
    max_date = train_df["Date"].max()
    ve1 = max_date
    vs1 = ve1 - pd.Timedelta(days=horizon - 1)
    te1 = vs1 - pd.Timedelta(days=1)
    ve2 = te1
    vs2 = ve2 - pd.Timedelta(days=horizon - 1)
    te2 = vs2 - pd.Timedelta(days=1)
    return [
        {"label": "Fold1_Recent", "train_end": te1, "val_start": vs1, "val_end": ve1},
        {"label": "Fold2_Past", "train_end": te2, "val_start": vs2, "val_end": ve2},
    ]


def make_folds_rolling(train_df: pd.DataFrame, n_folds: int = 6,
                       val_horizon: int = 180, stride: int = 90) -> List[dict]:
    """Rolling-origin folds (audit fix #1). Each fold validates on `val_horizon` days;
    folds are spaced by `stride`. Folds end at the most recent date and walk backward.
    Validation horizons may overlap; reporting uses MEDIAN MAE across folds.
    """
    max_date = train_df["Date"].max()
    folds: List[dict] = []
    for k in range(n_folds):
        ve = max_date - pd.Timedelta(days=k * stride)
        vs = ve - pd.Timedelta(days=val_horizon - 1)
        te = vs - pd.Timedelta(days=1)
        # Need at least BURN_IN_DAYS + 365 of history to train.
        if (te - train_df["Date"].min()).days < BURN_IN_DAYS + 30:
            break
        folds.append({"label": f"R{k+1:02d}", "train_end": te, "val_start": vs, "val_end": ve})
    return list(reversed(folds))


def run_backtest(train_df: pd.DataFrame, horizon: int, cfg: VariantConfig,
                 real_promo_dict: Dict[pd.Timestamp, float],
                 cv_mode: str = "rolling6",
                 rolling_horizon: int = 180,
                 rolling_stride: int = 90,
                 n_folds: int = 6,
                 test_max_date: Optional[pd.Timestamp] = None) -> Tuple[List[dict], dict]:
    if cv_mode == "2fold":
        folds = make_folds_2(train_df, horizon)
    elif cv_mode == "rolling6":
        folds = make_folds_rolling(train_df, n_folds=n_folds,
                                   val_horizon=rolling_horizon, stride=rolling_stride)
    else:
        raise ValueError(f"Unknown cv_mode={cv_mode}")

    fold_rows = []
    span_end = test_max_date if test_max_date is not None else train_df["Date"].max()
    promo_dict = resolve_promo_dict(cfg, real_promo_dict,
                                    span=(train_df["Date"].min(), span_end))

    for fd in folds:
        train_fold = train_df[train_df["Date"] <= fd["train_end"]].copy()
        val_fold = train_df[(train_df["Date"] >= fd["val_start"]) & (train_df["Date"] <= fd["val_end"])].copy()
        print(f"    {fd['label']}: train <= {fd['train_end'].date()}, val {fd['val_start'].date()} -> {fd['val_end'].date()}")

        X, y, feature_names, dates, weights = prepare_train_features_vectorized(train_fold, cfg, promo_dict)
        if len(X) < 100:
            raise ValueError(f"Variant {cfg.name} has insufficient training rows after filtering: {len(X)}")
        print(f"      train matrix: {X.shape[0]:,} rows x {X.shape[1]:,} cols")
        model = train_model(X, y, weights)
        rev_pred = recursive_predict(train_fold, val_fold["Date"].values, model, feature_names, cfg, promo_dict)
        cogs_pred = make_cogs_prediction(train_fold, rev_pred, val_fold["Date"].values, cfg.cogs_ratio_mode)
        ratio = cogs_ratio_from_train(train_fold)  # for logging only

        rev_mae = mean_absolute_error(val_fold["Revenue"].values, rev_pred)
        cogs_mae = mean_absolute_error(val_fold["COGS"].values, cogs_pred)
        comp_mae = (rev_mae + cogs_mae) / 2.0
        rev_rmse = mean_squared_error(val_fold["Revenue"].values, rev_pred, squared=False)
        cogs_rmse = mean_squared_error(val_fold["COGS"].values, cogs_pred, squared=False)
        comp_rmse = (rev_rmse + cogs_rmse) / 2.0
        print(f"      MAE: Revenue={rev_mae:,.0f}, COGS={cogs_mae:,.0f}, Composite={comp_mae:,.0f}")
        fold_rows.append({
            "variant": cfg.name,
            "fold": fd["label"],
            "train_end": fd["train_end"],
            "val_start": fd["val_start"],
            "val_end": fd["val_end"],
            "n_train_features": X.shape[1],
            "n_train_rows": X.shape[0],
            "cogs_ratio": ratio,
            "revenue_mae": rev_mae,
            "cogs_mae": cogs_mae,
            "composite_mae": comp_mae,
            "revenue_rmse": rev_rmse,
            "cogs_rmse": cogs_rmse,
            "composite_rmse": comp_rmse,
        })

    rev_arr = np.array([r["revenue_mae"] for r in fold_rows])
    cogs_arr = np.array([r["cogs_mae"] for r in fold_rows])
    comp_arr = np.array([r["composite_mae"] for r in fold_rows])
    summary = {
        "variant": cfg.name,
        "cv_mode": cv_mode,
        "n_folds": len(fold_rows),
        "mean_revenue_mae": float(np.mean(rev_arr)),
        "mean_cogs_mae": float(np.mean(cogs_arr)),
        "mean_composite_mae": float(np.mean(comp_arr)),
        "median_revenue_mae": float(np.median(rev_arr)),
        "median_cogs_mae": float(np.median(cogs_arr)),
        "median_composite_mae": float(np.median(comp_arr)),
        "std_composite_mae": float(np.std(comp_arr, ddof=1)) if len(comp_arr) > 1 else 0.0,
    }
    return fold_rows, summary


def generate_submission(
    train_df: pd.DataFrame,
    test_df_sorted: pd.DataFrame,
    cfg: VariantConfig,
    real_promo_dict: Dict[pd.Timestamp, float],
    out_dir: Path,
) -> Path:
    span = (train_df["Date"].min(), test_df_sorted["Date"].max())
    promo_dict = resolve_promo_dict(cfg, real_promo_dict, span=span)
    X, y, feature_names, dates, weights = prepare_train_features_vectorized(train_df, cfg, promo_dict)
    model = train_model(X, y, weights)
    rev_pred = recursive_predict(train_df, test_df_sorted["Date"].values, model, feature_names, cfg, promo_dict)
    cogs_pred = make_cogs_prediction(train_df, rev_pred, test_df_sorted["Date"].values, cfg.cogs_ratio_mode)

    sub_sorted = pd.DataFrame({
        "__orig_order": test_df_sorted["__orig_order"].values,
        "Date": test_df_sorted["Date"].dt.strftime("%Y-%m-%d"),
        "Revenue": rev_pred,
        "COGS": cogs_pred,
    })
    sub = sub_sorted.sort_values("__orig_order")[["Date", "Revenue", "COGS"]]
    out_path = out_dir / f"submission_batch2_{cfg.name}.csv"
    sub.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 2 cheap variants on the best single-table baseline")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with sales.csv, sample_submission.csv, promotions.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/batch2_variants", help="Output directory")
    parser.add_argument("--variants", nargs="*", default=None, help="Subset of variant names to run")
    parser.add_argument("--no-submissions", action="store_true", help="Only run backtest; do not generate submissions")
    parser.add_argument("--cv-mode", choices=["rolling6", "2fold"], default="rolling6",
                        help="rolling6 (default, audit-recommended) or legacy 2fold")
    parser.add_argument("--rolling-horizon", type=int, default=548,
                        help="Validation horizon in days for rolling folds (default 548 = test horizon)")
    parser.add_argument("--rolling-stride", type=int, default=90,
                        help="Stride between rolling fold ends in days (default 90)")
    parser.add_argument("--n-folds", type=int, default=6,
                        help="Number of rolling folds (default 6)")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_variants = get_variants()
    if args.variants:
        unknown = [v for v in args.variants if v not in all_variants]
        if unknown:
            raise ValueError(f"Unknown variants: {unknown}. Available: {sorted(all_variants)}")
        variants = {k: all_variants[k] for k in args.variants}
    else:
        variants = all_variants

    print(f"Using data_dir={data_dir}")
    print(f"Using out_dir={out_dir}")
    print(f"LightGBM available: {HAS_LGBM}")
    print(f"Running variants: {list(variants)}")

    train, test, horizon = load_data(data_dir)
    real_promo_dict = load_real_promo_dict(data_dir)
    print(f"Real promo calendar dates loaded: {len(real_promo_dict):,}")
    print(f"CV mode: {args.cv_mode}"
          + (f" (n_folds={args.n_folds}, horizon={args.rolling_horizon}d, stride={args.rolling_stride}d)"
             if args.cv_mode == "rolling6" else ""))

    fold_records = []
    summary_records = []
    start = datetime.now()

    for name, cfg in variants.items():
        print("\n" + "=" * 90)
        print(f"VARIANT: {name}")
        print("=" * 90)
        folds, summary = run_backtest(
            train, horizon, cfg, real_promo_dict,
            cv_mode=args.cv_mode,
            rolling_horizon=args.rolling_horizon,
            rolling_stride=args.rolling_stride,
            n_folds=args.n_folds,
            test_max_date=test["Date"].max(),
        )
        fold_records.extend(folds)
        summary_records.append(summary)

        if not args.no_submissions:
            print(f"    Generating final submission for {name}...")
            path = generate_submission(train, test, cfg, real_promo_dict, out_dir)
            summary["submission_path"] = str(path)
            print(f"    Saved: {path}")

        # Save after each variant so partial results survive interruptions.
        # Audit fix #1: rank by MEDIAN composite MAE across folds (robust to fold noise).
        rank_col = "median_composite_mae" if args.cv_mode == "rolling6" else "mean_composite_mae"
        pd.DataFrame(fold_records).to_csv(out_dir / "batch2_fold_results.csv", index=False)
        pd.DataFrame(summary_records).sort_values(rank_col).to_csv(out_dir / "batch2_summary.csv", index=False)

    rank_col = "median_composite_mae" if args.cv_mode == "rolling6" else "mean_composite_mae"
    summary_df = pd.DataFrame(summary_records).sort_values(rank_col)
    print("\n" + "=" * 90)
    print(f"BATCH 2 SUMMARY -- ranked by {rank_col} (lower is better)")
    print("=" * 90)
    cols = ["variant", "n_folds", "mean_revenue_mae", "mean_cogs_mae",
            "mean_composite_mae", "median_composite_mae", "std_composite_mae"]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:,.0f}"))
    print(f"\nSaved fold results: {out_dir / 'batch2_fold_results.csv'}")
    print(f"Saved summary:      {out_dir / 'batch2_summary.csv'}")
    print(f"Elapsed: {(datetime.now() - start).total_seconds():.1f}s")


if __name__ == "__main__":
    main()
