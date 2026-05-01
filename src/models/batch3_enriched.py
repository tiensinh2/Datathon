"""
Batch 3 -- Feature-enriched variants building on the batch2 baseline.

Adds:
1. recent-window seasonal averages (last 3 years instead of full expanding)
2. web traffic monthly seasonal patterns (static calendar features)
3. year trend feature
4. monthly inventory seasonal patterns

All enrichment features are static/calendar-based so they work at both
train and test time even though auxiliary tables end at 2022-12-31.

Assumed input files: data/raw/sales.csv, data/raw/sample_submission.csv,
    data/raw/promotions.csv, data/raw/web_traffic.csv, data/raw/inventory.csv
Assumed key columns: Date
Target column: Revenue (predicted by model), COGS (by ratio)
Validation split rule: 4-fold rolling-origin, 548-day horizon, 365-day stride
Feature families: lags, rolling, calendar, Tet, promo, web_traffic_seasonal,
    inventory_seasonal, recent_seasonal, year_trend
Leakage check: All features are either calendar-derived or lagged.
    Web traffic / inventory seasonals are averages across all training years.
Expected output files: outputs/batch3_enriched/*.csv
"""
import argparse
import os
import sys
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# Import shared functionality from batch2
# ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from batch2_best_variants import (
    RANDOM_STATE, DEFAULT_LAGS, ROLLING_WINDOWS, BURN_IN_DAYS, TET_DATES,
    RECURRING_PROMOS, VariantConfig,
    resolve_data_dir, load_data, load_real_promo_dict, resolve_promo_dict,
    days_to_tet_nonnegative, tet_year_index,
    add_calendar_features, transform_y, inverse_pred, train_model,
    cogs_ratio_from_train, make_cogs_prediction,
    make_folds_2, make_folds_rolling,
)

np.random.seed(RANDOM_STATE)


# ──────────────────────────────────────────────────────────────
# Static seasonal features from auxiliary tables
# ──────────────────────────────────────────────────────────────

def build_web_traffic_monthly(data_dir: Path) -> Dict[int, Dict[str, float]]:
    """Build monthly average web traffic features (static calendar).
    Returns: {month_int: {sessions_monthly: float, visitors_monthly: float, pageviews_monthly: float}}
    """
    wt_path = data_dir / "web_traffic.csv"
    if not wt_path.exists():
        return {}
    wt = pd.read_csv(wt_path, parse_dates=["date"])
    wt_daily = wt.groupby("date").agg(
        sessions=("sessions", "sum"),
        visitors=("unique_visitors", "sum"),
        pageviews=("page_views", "sum"),
    ).reset_index()
    wt_daily["month"] = wt_daily["date"].dt.month
    monthly = wt_daily.groupby("month").agg(
        sessions_monthly=("sessions", "mean"),
        visitors_monthly=("visitors", "mean"),
        pageviews_monthly=("pageviews", "mean"),
    ).to_dict(orient="index")
    return monthly


def build_inventory_monthly(data_dir: Path) -> Dict[int, Dict[str, float]]:
    """Build monthly average inventory features (static calendar).
    Returns: {month_int: {avg_stock: float, avg_fill_rate: float, avg_stockout_rate: float}}
    """
    inv_path = data_dir / "inventory.csv"
    if not inv_path.exists():
        return {}
    inv = pd.read_csv(inv_path)
    monthly = inv.groupby("month").agg(
        avg_stock=("stock_on_hand", "mean"),
        avg_fill_rate=("fill_rate", "mean"),
        avg_stockout_rate=("stockout_flag", "mean"),
        avg_sell_through=("sell_through_rate", "mean"),
    ).to_dict(orient="index")
    return monthly


def add_enrichment_features(
    df: pd.DataFrame,
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    train_start_year: int = 2012,
) -> pd.DataFrame:
    """Add enrichment features to a DataFrame that already has calendar features."""
    # Web traffic seasonal (by month)
    if wt_monthly:
        df["wt_sessions_monthly"] = df["month"].map(
            lambda m: wt_monthly.get(m, {}).get("sessions_monthly", np.nan))
        df["wt_visitors_monthly"] = df["month"].map(
            lambda m: wt_monthly.get(m, {}).get("visitors_monthly", np.nan))

    # Inventory seasonal (by month)
    if inv_monthly:
        df["inv_avg_stock"] = df["month"].map(
            lambda m: inv_monthly.get(m, {}).get("avg_stock", np.nan))
        df["inv_avg_fill_rate"] = df["month"].map(
            lambda m: inv_monthly.get(m, {}).get("avg_fill_rate", np.nan))
        df["inv_avg_stockout_rate"] = df["month"].map(
            lambda m: inv_monthly.get(m, {}).get("avg_stockout_rate", np.nan))

    # Year trend: years since train start (captures structural decline/recovery)
    df["year_trend"] = df["Date"].dt.year - train_start_year
    # Fractional year for finer trend
    df["year_frac"] = (df["Date"] - pd.Timestamp(f"{train_start_year}-01-01")).dt.days / 365.25

    return df


# ──────────────────────────────────────────────────────────────
# Modified feature preparation with recent-window seasonal averages
# ──────────────────────────────────────────────────────────────

def prepare_train_features_enriched(
    train_df: pd.DataFrame,
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    recent_years: int = 4,
    burnin: int = BURN_IN_DAYS,
) -> Tuple[pd.DataFrame, np.ndarray, List[str], pd.Series, Optional[np.ndarray]]:
    df = train_df[["Date", "Revenue"]].copy()
    df = add_calendar_features(df, promo_dict=promo_dict, cfg=cfg)
    df = add_enrichment_features(df, wt_monthly, inv_monthly,
                                  train_start_year=train_df["Date"].dt.year.min())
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

    # Expanding seasonal averages (full history, same as batch2)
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

    # ENRICHMENT: Recent-window seasonal averages (last N years only)
    recent_days = recent_years * 365
    recent_avg_dow = []
    recent_avg_month = []
    for i in range(len(df)):
        if i == 0:
            recent_avg_dow.append(np.nan)
            recent_avg_month.append(np.nan)
            continue
        start_idx = max(0, i - recent_days)
        past = df.iloc[start_idx:i]
        cur_dow = df.iloc[i]["dayofweek"]
        cur_month = df.iloc[i]["month"]
        m1 = past["dayofweek"] == cur_dow
        m2 = past["month"] == cur_month
        recent_avg_dow.append(past.loc[m1, "Revenue"].mean() if m1.any() else np.nan)
        recent_avg_month.append(past.loc[m2, "Revenue"].mean() if m2.any() else np.nan)
    df["recent_avg_revenue_by_dayofweek"] = recent_avg_dow
    df["recent_avg_revenue_by_month"] = recent_avg_month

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


def engineer_features_for_row_enriched(
    history_df: pd.DataFrame,
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    train_start_year: int = 2012,
    recent_years: int = 4,
) -> pd.DataFrame:
    """Like batch2's engineer_features_for_row but with enrichment features."""
    df = history_df.copy()
    df = add_calendar_features(df, promo_dict=promo_dict, cfg=cfg)
    df = add_enrichment_features(df, wt_monthly, inv_monthly,
                                  train_start_year=train_start_year)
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

    # Recent-window seasonal averages
    recent_days = recent_years * 365
    start_idx = max(0, idx - recent_days)
    recent_data = df.iloc[start_idx:idx]
    rmask_dow = recent_data["dayofweek"] == cur_dow
    rmask_month = recent_data["month"] == cur_month
    df.loc[idx, "recent_avg_revenue_by_dayofweek"] = recent_data.loc[rmask_dow, "Revenue"].mean() if rmask_dow.any() else np.nan
    df.loc[idx, "recent_avg_revenue_by_month"] = recent_data.loc[rmask_month, "Revenue"].mean() if rmask_month.any() else np.nan

    return df


def recursive_predict_enriched(
    train_df: pd.DataFrame,
    future_dates,
    model: object,
    feature_names: List[str],
    cfg: VariantConfig,
    promo_dict: Dict[pd.Timestamp, float],
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    recent_years: int = 4,
) -> np.ndarray:
    history = train_df[["Date", "Revenue"]].copy()
    train_start_year = train_df["Date"].dt.year.min()
    preds: List[float] = []
    for step, dt in enumerate(future_dates):
        history = pd.concat([history, pd.DataFrame({"Date": [pd.Timestamp(dt)], "Revenue": [np.nan]})], ignore_index=True)
        history = engineer_features_for_row_enriched(
            history, cfg, promo_dict, wt_monthly, inv_monthly,
            train_start_year=train_start_year, recent_years=recent_years,
        )
        raw_pred = model.predict(history.iloc[-1:][feature_names])[0]
        pred = float(inverse_pred(np.array([raw_pred]), cfg.target_transform)[0])
        preds.append(pred)
        history.loc[len(history) - 1, "Revenue"] = pred
        if (step + 1) % 100 == 0:
            print(f"      step {step + 1}/{len(future_dates)}")
    return np.array(preds)


# ──────────────────────────────────────────────────────────────
# Backtest and submission (enriched)
# ──────────────────────────────────────────────────────────────

def run_backtest_enriched(
    train_df: pd.DataFrame, horizon: int, cfg: VariantConfig,
    real_promo_dict: Dict[pd.Timestamp, float],
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    cv_mode: str = "rolling4",
    rolling_horizon: int = 548,
    rolling_stride: int = 365,
    n_folds: int = 4,
    test_max_date: Optional[pd.Timestamp] = None,
    recent_years: int = 4,
) -> Tuple[List[dict], dict]:
    if cv_mode == "2fold":
        folds = make_folds_2(train_df, horizon)
    else:
        folds = make_folds_rolling(train_df, n_folds=n_folds,
                                    val_horizon=rolling_horizon, stride=rolling_stride)
    fold_rows = []
    span_end = test_max_date if test_max_date is not None else train_df["Date"].max()
    promo_dict = resolve_promo_dict(cfg, real_promo_dict,
                                    span=(train_df["Date"].min(), span_end))

    for fd in folds:
        train_fold = train_df[train_df["Date"] <= fd["train_end"]].copy()
        val_fold = train_df[(train_df["Date"] >= fd["val_start"]) & (train_df["Date"] <= fd["val_end"])].copy()
        print(f"    {fd['label']}: train <= {fd['train_end'].date()}, val {fd['val_start'].date()} -> {fd['val_end'].date()}")

        X, y, feature_names, dates, weights = prepare_train_features_enriched(
            train_fold, cfg, promo_dict, wt_monthly, inv_monthly,
            recent_years=recent_years,
        )
        if len(X) < 100:
            raise ValueError(f"Variant {cfg.name} has insufficient training rows: {len(X)}")
        print(f"      train matrix: {X.shape[0]:,} rows x {X.shape[1]:,} cols")
        model = train_model(X, y, weights)
        rev_pred = recursive_predict_enriched(
            train_fold, val_fold["Date"].values, model, feature_names, cfg, promo_dict,
            wt_monthly, inv_monthly, recent_years=recent_years,
        )
        cogs_pred = make_cogs_prediction(train_fold, rev_pred, val_fold["Date"].values, cfg.cogs_ratio_mode)
        ratio = cogs_ratio_from_train(train_fold)

        rev_mae = mean_absolute_error(val_fold["Revenue"].values, rev_pred)
        cogs_mae = mean_absolute_error(val_fold["COGS"].values, cogs_pred)
        comp_mae = (rev_mae + cogs_mae) / 2.0
        rev_rmse = mean_squared_error(val_fold["Revenue"].values, rev_pred, squared=False)
        cogs_rmse = mean_squared_error(val_fold["COGS"].values, cogs_pred, squared=False)
        print(f"      MAE: Revenue={rev_mae:,.0f}, COGS={cogs_mae:,.0f}, Composite={comp_mae:,.0f}")
        fold_rows.append({
            "variant": cfg.name, "fold": fd["label"],
            "train_end": fd["train_end"], "val_start": fd["val_start"], "val_end": fd["val_end"],
            "n_train_features": X.shape[1], "n_train_rows": X.shape[0],
            "cogs_ratio": ratio, "revenue_mae": rev_mae, "cogs_mae": cogs_mae,
            "composite_mae": comp_mae, "revenue_rmse": rev_rmse, "cogs_rmse": cogs_rmse,
        })

    rev_arr = np.array([r["revenue_mae"] for r in fold_rows])
    cogs_arr = np.array([r["cogs_mae"] for r in fold_rows])
    comp_arr = np.array([r["composite_mae"] for r in fold_rows])
    summary = {
        "variant": cfg.name, "cv_mode": cv_mode, "n_folds": len(fold_rows),
        "mean_revenue_mae": float(np.mean(rev_arr)),
        "mean_cogs_mae": float(np.mean(cogs_arr)),
        "mean_composite_mae": float(np.mean(comp_arr)),
        "median_composite_mae": float(np.median(comp_arr)),
        "std_composite_mae": float(np.std(comp_arr, ddof=1)) if len(comp_arr) > 1 else 0.0,
    }
    return fold_rows, summary


def generate_submission_enriched(
    train_df: pd.DataFrame, test_df_sorted: pd.DataFrame,
    cfg: VariantConfig, real_promo_dict: Dict[pd.Timestamp, float],
    wt_monthly: Dict[int, Dict[str, float]],
    inv_monthly: Dict[int, Dict[str, float]],
    out_dir: Path, recent_years: int = 4,
) -> Path:
    span = (train_df["Date"].min(), test_df_sorted["Date"].max())
    promo_dict = resolve_promo_dict(cfg, real_promo_dict, span=span)
    X, y, feature_names, dates, weights = prepare_train_features_enriched(
        train_df, cfg, promo_dict, wt_monthly, inv_monthly, recent_years=recent_years,
    )
    model = train_model(X, y, weights)
    rev_pred = recursive_predict_enriched(
        train_df, test_df_sorted["Date"].values, model, feature_names, cfg, promo_dict,
        wt_monthly, inv_monthly, recent_years=recent_years,
    )
    cogs_pred = make_cogs_prediction(train_df, rev_pred, test_df_sorted["Date"].values, cfg.cogs_ratio_mode)

    sub_sorted = pd.DataFrame({
        "__orig_order": test_df_sorted["__orig_order"].values,
        "Date": test_df_sorted["Date"].dt.strftime("%Y-%m-%d"),
        "Revenue": rev_pred, "COGS": cogs_pred,
    })
    sub = sub_sorted.sort_values("__orig_order")[["Date", "Revenue", "COGS"]]
    out_path = out_dir / f"submission_batch3_{cfg.name}.csv"
    sub.to_csv(out_path, index=False)
    return out_path


# ──────────────────────────────────────────────────────────────
# Variant definitions
# ──────────────────────────────────────────────────────────────

def get_variants() -> Dict[str, VariantConfig]:
    return {
        # Baseline (same as batch2 blend_50_50 but with enrichment features)
        "enriched_baseline": VariantConfig(
            name="enriched_baseline", lag_windows=DEFAULT_LAGS, target_transform="raw",
            cogs_ratio_mode="blend_50_50",
        ),
        # Recent train only (2019+) with enrichment
        "enriched_recent2019": VariantConfig(
            name="enriched_recent2019", lag_windows=DEFAULT_LAGS, target_transform="raw",
            train_start="2019-01-01", cogs_ratio_mode="blend_50_50",
        ),
        # Time decay (hl=730 days)
        "enriched_decay730": VariantConfig(
            name="enriched_decay730", lag_windows=DEFAULT_LAGS, target_transform="raw",
            decay_halflife_days=730.0, cogs_ratio_mode="blend_50_50",
        ),
        # Time decay (hl=1095 = 3 years)
        "enriched_decay1095": VariantConfig(
            name="enriched_decay1095", lag_windows=DEFAULT_LAGS, target_transform="raw",
            decay_halflife_days=1095.0, cogs_ratio_mode="blend_50_50",
        ),
        # No promo (since promo features hurt on LB)
        "enriched_no_promo": VariantConfig(
            name="enriched_no_promo", lag_windows=DEFAULT_LAGS, target_transform="raw",
            promo_mode="none", cogs_ratio_mode="blend_50_50",
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Batch 3: enriched feature variants")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="outputs/batch3_enriched")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--no-submissions", action="store_true")
    parser.add_argument("--cv-mode", choices=["rolling4", "2fold"], default="rolling4")
    parser.add_argument("--rolling-horizon", type=int, default=548)
    parser.add_argument("--rolling-stride", type=int, default=365)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--recent-years", type=int, default=4,
                        help="Window for recent seasonal averages (default 4 years)")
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

    print(f"data_dir={data_dir}")
    print(f"out_dir={out_dir}")
    print(f"LightGBM available: {HAS_LGBM}")
    print(f"Variants: {list(variants)}")

    train, test, horizon = load_data(data_dir)
    real_promo_dict = load_real_promo_dict(data_dir)
    wt_monthly = build_web_traffic_monthly(data_dir)
    inv_monthly = build_inventory_monthly(data_dir)
    print(f"Web traffic monthly features: {len(wt_monthly)} months")
    print(f"Inventory monthly features: {len(inv_monthly)} months")
    print(f"CV mode: {args.cv_mode} (n_folds={args.n_folds}, horizon={args.rolling_horizon}d, stride={args.rolling_stride}d)")
    print(f"Recent seasonal window: {args.recent_years} years")

    fold_records = []
    summary_records = []
    start_time = datetime.now()

    for name, cfg in variants.items():
        print(f"\n{'='*80}\nVARIANT: {name}\n{'='*80}")
        folds, summary = run_backtest_enriched(
            train, horizon, cfg, real_promo_dict, wt_monthly, inv_monthly,
            cv_mode=args.cv_mode,
            rolling_horizon=args.rolling_horizon,
            rolling_stride=args.rolling_stride,
            n_folds=args.n_folds,
            test_max_date=test["Date"].max(),
            recent_years=args.recent_years,
        )
        fold_records.extend(folds)
        summary_records.append(summary)

        if not args.no_submissions:
            print(f"    Generating submission for {name}...")
            path = generate_submission_enriched(
                train, test, cfg, real_promo_dict, wt_monthly, inv_monthly,
                out_dir, recent_years=args.recent_years,
            )
            summary["submission_path"] = str(path)
            print(f"    Saved: {path}")

        # Save incrementally
        rank_col = "median_composite_mae"
        pd.DataFrame(fold_records).to_csv(out_dir / "batch3_fold_results.csv", index=False)
        pd.DataFrame(summary_records).sort_values(rank_col).to_csv(out_dir / "batch3_summary.csv", index=False)

    summary_df = pd.DataFrame(summary_records).sort_values("median_composite_mae")
    print(f"\n{'='*80}")
    print("BATCH 3 SUMMARY — ranked by median_composite_mae")
    print("="*80)
    cols = ["variant", "n_folds", "mean_revenue_mae", "mean_cogs_mae",
            "mean_composite_mae", "median_composite_mae", "std_composite_mae"]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:,.0f}"))
    print(f"\nElapsed: {(datetime.now() - start_time).total_seconds():.1f}s")


if __name__ == "__main__":
    main()
