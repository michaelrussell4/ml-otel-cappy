"""Data quality auditing, log aggregation, strictly causal feature engineering, and chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_otel_cappy.schemas import (
    CATEGORICAL_FEATURE_COLS,
    HORIZON_STEPS,
    METRIC_BOUNDS,
    RAW_METRIC_COLS,
    TARGET_HEALTH_COL,
    TARGET_OUTAGE_COL,
)

ROLLING_SIGNAL_COLS: list[str] = [
    "system_cpu_utilization",
    "system_memory_utilization",
    "system_disk_utilization",
    "system_disk_iowait_pct",
    "http_request_latency_p95_ms",
    "http_error_rate_pct",
    "health_score",
    "vm_build_queue_depth",
]

SUM_EVENT_COLS: list[str] = [
    "container_restart_count",
    "systemd_timer_failures",
    "log_warn_count",
    "log_error_count",
    "log_fatal_count",
]

HEALTH_LAG_STEPS: dict[str, int] = {
    "health_lag_1": 1,     # 5m
    "health_lag_3": 3,     # 15m
    "health_lag_6": 6,     # 30m
    "health_lag_12": 12,   # 60m
    "health_lag_24": 24,   # 2h
    "health_lag_288": 288, # 24h
}


def audit_and_clean_metrics(df_metrics: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit raw OTel metrics for corrupt out-of-range values and missingness.

    Replaces invalid out-of-range measurements with NaN rather than dropping rows,
    and attaches explicit binary missingness/applicability indicator features.
    """
    df = df_metrics.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    raw_missing_counts = {
        col: int(df[col].isna().sum()) for col in RAW_METRIC_COLS if col in df.columns
    }
    corrupt_counts: dict[str, int] = {}

    for col, (lo, hi) in METRIC_BOUNDS.items():
        if col not in df.columns:
            continue
        series = df[col]
        bad_mask = pd.Series(False, index=df.index)
        if lo is not None:
            bad_mask = bad_mask | (series < lo)
        if hi is not None:
            bad_mask = bad_mask | (series > hi)
        bad_mask = bad_mask.fillna(False)
        n_bad = int(bad_mask.sum())
        corrupt_counts[col] = n_bad
        if n_bad > 0:
            df.loc[bad_mask, col] = np.nan

    # Explicit missingness & applicability flags (created after invalid -> NaN)
    df["cpu_scrape_missing"] = df["system_cpu_utilization"].isna().astype(int)
    df["latency_scrape_missing"] = df["http_request_latency_p95_ms"].isna().astype(int)
    df["iowait_scrape_missing"] = df["system_disk_iowait_pct"].isna().astype(int)
    df["timer_metric_applicable"] = (df["infra_type"] == "timer_vm").astype(int)

    post_missing_counts = {
        col: int(df[col].isna().sum()) for col in RAW_METRIC_COLS if col in df.columns
    }
    n_rows = int(len(df))
    report = {
        "total_rows": n_rows,
        "corrupt_counts_by_column": corrupt_counts,
        "total_corrupt_values_sanitized": int(sum(corrupt_counts.values())),
        "raw_missing_counts": raw_missing_counts,
        "post_clean_missing_counts": post_missing_counts,
        "post_clean_missing_pct": {
            col: round(100.0 * cnt / max(n_rows, 1), 3)
            for col, cnt in post_missing_counts.items()
        },
    }
    return df, report


def aggregate_otel_logs(df_logs: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Aggregate raw OTel log records into 5-minute severity counts per app."""
    if df_logs.empty:
        return pd.DataFrame(
            columns=[
                "app_id",
                "timestamp",
                "log_info_count",
                "log_warn_count",
                "log_error_count",
                "log_fatal_count",
                "log_total_count",
                "log_error_ratio",
            ]
        )

    logs = df_logs.copy()
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], utc=True).dt.floor(freq)
    counts = (
        logs.groupby(["app_id", "timestamp", "severity_text"])
        .size()
        .unstack(fill_value=0)
    )
    for sev in ("INFO", "WARN", "ERROR", "FATAL"):
        if sev not in counts.columns:
            counts[sev] = 0

    agg = pd.DataFrame(index=counts.index)
    agg["log_info_count"] = counts["INFO"].astype(float)
    agg["log_warn_count"] = counts["WARN"].astype(float)
    agg["log_error_count"] = counts["ERROR"].astype(float)
    agg["log_fatal_count"] = counts["FATAL"].astype(float)
    agg["log_total_count"] = (
        agg["log_info_count"]
        + agg["log_warn_count"]
        + agg["log_error_count"]
        + agg["log_fatal_count"]
    )
    agg["log_error_ratio"] = (
        (agg["log_error_count"] + agg["log_fatal_count"])
        / np.maximum(agg["log_total_count"], 1.0)
    )
    return agg.reset_index()


def get_feature_columns() -> tuple[list[str], list[str], list[str]]:
    """Return (all_feature_cols, numeric_feature_cols, categorical_feature_cols)."""
    numeric_cols: list[str] = []
    numeric_cols.extend(RAW_METRIC_COLS)
    numeric_cols.append("health_score")
    numeric_cols.extend(
        [
            "cpu_scrape_missing",
            "latency_scrape_missing",
            "iowait_scrape_missing",
            "timer_metric_applicable",
            "log_info_count",
            "log_warn_count",
            "log_error_count",
            "log_fatal_count",
            "log_total_count",
            "log_error_ratio",
        ]
    )

    for col in ROLLING_SIGNAL_COLS:
        numeric_cols.extend(
            [
                f"{col}_roll30m_mean",
                f"{col}_roll30m_max",
                f"{col}_roll60m_mean",
                f"{col}_roll60m_std",
                f"{col}_delta30m",
                f"{col}_delta60m",
            ]
        )

    for col in SUM_EVENT_COLS:
        numeric_cols.extend(
            [
                f"{col}_sum15m",
                f"{col}_sum30m",
                f"{col}_sum60m",
            ]
        )

    numeric_cols.extend(HEALTH_LAG_STEPS.keys())
    numeric_cols.extend(["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_business_hours"])

    all_cols = numeric_cols + list(CATEGORICAL_FEATURE_COLS)
    return all_cols, numeric_cols, list(CATEGORICAL_FEATURE_COLS)


def build_features(
    df_metrics_clean: pd.DataFrame,
    df_logs_agg: pd.DataFrame,
    include_targets: bool = True,
    horizon_steps: int = HORIZON_STEPS,
) -> tuple[pd.DataFrame, list[str], dict]:
    """Join metrics + log counts and engineer strictly causal rolling/lag features."""
    df = df_metrics_clean.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    logs_agg = df_logs_agg.copy()
    if not logs_agg.empty:
        logs_agg["timestamp"] = pd.to_datetime(logs_agg["timestamp"], utc=True)
        df = df.merge(logs_agg, on=["app_id", "timestamp"], how="left")
    else:
        for c in (
            "log_info_count",
            "log_warn_count",
            "log_error_count",
            "log_fatal_count",
            "log_total_count",
            "log_error_ratio",
        ):
            df[c] = 0.0

    for c in (
        "log_info_count",
        "log_warn_count",
        "log_error_count",
        "log_fatal_count",
        "log_total_count",
        "log_error_ratio",
    ):
        df[c] = df[c].fillna(0.0)

    df = df.sort_values(["app_id", "timestamp"]).reset_index(drop=True)

    # Ensure indicator flags exist even when called directly on pre-cleaned DataFrames
    if "cpu_scrape_missing" not in df.columns:
        df["cpu_scrape_missing"] = df["system_cpu_utilization"].isna().astype(int)
    if "latency_scrape_missing" not in df.columns:
        df["latency_scrape_missing"] = df["http_request_latency_p95_ms"].isna().astype(int)
    if "iowait_scrape_missing" not in df.columns:
        df["iowait_scrape_missing"] = df["system_disk_iowait_pct"].isna().astype(int)
    if "timer_metric_applicable" not in df.columns:
        df["timer_metric_applicable"] = (df["infra_type"] == "timer_vm").astype(int)

    # Compute causal groupwise rolling, delta, and lag features
    grouped_frames: list[pd.DataFrame] = []
    for _, g in df.groupby("app_id", sort=False):
        g = g.copy()
        new_cols: dict[str, pd.Series] = {}

        for col in ROLLING_SIGNAL_COLS:
            # Backward-only ffill used strictly for smooth rolling/delta calculation
            s_causal = g[col].ffill()
            new_cols[f"{col}_roll30m_mean"] = s_causal.rolling(6, min_periods=1).mean()
            new_cols[f"{col}_roll30m_max"] = s_causal.rolling(6, min_periods=1).max()
            new_cols[f"{col}_roll60m_mean"] = s_causal.rolling(12, min_periods=1).mean()
            new_cols[f"{col}_roll60m_std"] = s_causal.rolling(12, min_periods=1).std().fillna(0.0)
            new_cols[f"{col}_delta30m"] = (s_causal - s_causal.shift(6)).fillna(0.0)
            new_cols[f"{col}_delta60m"] = (s_causal - s_causal.shift(12)).fillna(0.0)

        for col in SUM_EVENT_COLS:
            s_zero = g[col].fillna(0.0)
            new_cols[f"{col}_sum15m"] = s_zero.rolling(3, min_periods=1).sum()
            new_cols[f"{col}_sum30m"] = s_zero.rolling(6, min_periods=1).sum()
            new_cols[f"{col}_sum60m"] = s_zero.rolling(12, min_periods=1).sum()

        health_causal = g["health_score"].ffill()
        for lag_name, lag_steps in HEALTH_LAG_STEPS.items():
            new_cols[lag_name] = health_causal.shift(lag_steps)

        if include_targets:
            # Future targets: strictly (t, t + horizon_steps * 5m]
            future_outage_windows = [
                g["is_outage"].shift(-step) for step in range(1, horizon_steps + 1)
            ]
            future_outage_df = pd.concat(future_outage_windows, axis=1)
            new_cols[TARGET_OUTAGE_COL] = future_outage_df.max(axis=1)
            new_cols[TARGET_HEALTH_COL] = g["health_score"].shift(-horizon_steps)

        g_feat = pd.concat([g, pd.DataFrame(new_cols, index=g.index)], axis=1)
        grouped_frames.append(g_feat)

    df_out = pd.concat(grouped_frames, ignore_index=True)

    # Cyclical time features
    hour_frac = df_out["timestamp"].dt.hour + df_out["timestamp"].dt.minute / 60.0
    dow = df_out["timestamp"].dt.dayofweek
    df_out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    df_out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    df_out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df_out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df_out["is_business_hours"] = ((hour_frac >= 8.0) & (hour_frac <= 18.0) & (dow < 5)).astype(int)

    rows_before_target_drop = int(len(df_out))
    rows_dropped_no_target = 0
    if include_targets:
        valid_mask = df_out[TARGET_HEALTH_COL].notna() & df_out[TARGET_OUTAGE_COL].notna()
        rows_dropped_no_target = int((~valid_mask).sum())
        df_out = df_out.loc[valid_mask].copy()
        df_out[TARGET_OUTAGE_COL] = df_out[TARGET_OUTAGE_COL].astype(int)

    df_out = df_out.sort_values(["timestamp", "app_id"]).reset_index(drop=True)
    all_feature_cols, numeric_cols, cat_cols = get_feature_columns()

    metadata = {
        "rows_before_target_drop": rows_before_target_drop,
        "rows_dropped_no_horizon_target": rows_dropped_no_target,
        "rows_after_feature_build": int(len(df_out)),
        "n_features": len(all_feature_cols),
        "n_numeric_features": len(numeric_cols),
        "n_categorical_features": len(cat_cols),
        "horizon_minutes": horizon_steps * 5,
    }
    return df_out, all_feature_cols, metadata


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    embargo_minutes: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Perform a strict chronological train / validation / test split with embargo gaps."""
    ts_unique = np.sort(df["timestamp"].unique())
    n_ts = len(ts_unique)
    train_end_idx = int(np.floor(n_ts * train_frac)) - 1
    val_end_idx = int(np.floor(n_ts * (train_frac + val_frac))) - 1

    train_end_ts = pd.Timestamp(ts_unique[train_end_idx])
    val_end_ts = pd.Timestamp(ts_unique[val_end_idx])
    embargo = pd.Timedelta(minutes=embargo_minutes)

    train_mask = df["timestamp"] <= train_end_ts
    val_mask = (df["timestamp"] > train_end_ts + embargo) & (df["timestamp"] <= val_end_ts)
    test_mask = df["timestamp"] > val_end_ts + embargo

    df_train = df.loc[train_mask].copy().reset_index(drop=True)
    df_val = df.loc[val_mask].copy().reset_index(drop=True)
    df_test = df.loc[test_mask].copy().reset_index(drop=True)

    info = {
        "embargo_minutes": embargo_minutes,
        "train_start": str(df_train["timestamp"].min()),
        "train_end": str(df_train["timestamp"].max()),
        "train_rows": int(len(df_train)),
        "train_outage_rate": round(float(df_train[TARGET_OUTAGE_COL].mean()), 4),
        "val_start": str(df_val["timestamp"].min()),
        "val_end": str(df_val["timestamp"].max()),
        "val_rows": int(len(df_val)),
        "val_outage_rate": round(float(df_val[TARGET_OUTAGE_COL].mean()), 4),
        "test_start": str(df_test["timestamp"].min()),
        "test_end": str(df_test["timestamp"].max()),
        "test_rows": int(len(df_test)),
        "test_outage_rate": round(float(df_test[TARGET_OUTAGE_COL].mean()), 4),
    }
    return df_train, df_val, df_test, info
