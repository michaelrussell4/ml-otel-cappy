"""Training, time-series diagnostics, rigorous evaluation, and export pipeline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "passive")

import dill
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from ml_otel_cappy.features import (
    aggregate_otel_logs,
    audit_and_clean_metrics,
    build_features,
    chronological_split,
    get_feature_columns,
)
from ml_otel_cappy.palantir_adapter import (
    PlatformHealthModelAdapter,
    build_feature_risk_profile,
)
from ml_otel_cappy.schemas import (
    ARTIFACTS_DIR,
    DATA_DIR,
    TARGET_HEALTH_COL,
    TARGET_OUTAGE_COL,
)


class PersistenceHealthForecaster(BaseEstimator, RegressorMixin):
    """Baseline forecaster predicting future_health_score_60m == current health_score."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> PersistenceHealthForecaster:
        if "health_score" in X.columns:
            self.fallback_median_ = float(np.nanmedian(X["health_score"].to_numpy(dtype=float)))
        else:
            self.fallback_median_ = 85.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        vals = pd.to_numeric(X["health_score"], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isfinite(vals), vals, self.fallback_median_)


def _make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps)
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def run_timeseries_diagnostics(df_train: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Run ADF stationarity tests and 24h seasonal decomposition per app on train data."""
    diagnostics: dict[str, dict[str, Any]] = {}
    for app_id, g in df_train.groupby("app_id"):
        g_sorted = g.sort_values("timestamp").set_index("timestamp")
        hourly = g_sorted["health_score"].resample("1h").mean().interpolate(limit_direction="both")
        adf_stat, adf_p, _, _, _, _ = adfuller(
            hourly.to_numpy(dtype=float),
            autolag="AIC",
            result_object=False,
        )

        seasonal_strength = 0.0
        if len(hourly) >= 48:
            decomp = seasonal_decompose(
                hourly,
                model="additive",
                period=24,
                extrapolate_trend="period",
            )
            var_resid = float(np.var(decomp.resid))
            var_sr = float(np.var(decomp.seasonal + decomp.resid))
            if var_sr > 1e-9:
                seasonal_strength = float(max(0.0, 1.0 - var_resid / var_sr))

        diagnostics[str(app_id)] = {
            "n_hourly_points": int(len(hourly)),
            "adf_statistic": round(float(adf_stat), 4),
            "adf_pvalue": round(float(adf_p), 6),
            "is_stationary_5pct": bool(adf_p < 0.05),
            "diurnal_seasonal_strength": round(seasonal_strength, 4),
            "mean_health": round(float(hourly.mean()), 2),
            "std_health": round(float(hourly.std()), 2),
        }
    return diagnostics


def fit_and_predict_holt_winters(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
) -> np.ndarray:
    """Fit additive Holt-Winters (period=24h) on train per app, then filter causally on eval."""
    t0 = time.perf_counter()
    preds = np.zeros(len(df_eval), dtype=float)
    combined = pd.concat(
        [
            df_train[["app_id", "timestamp", "health_score"]],
            df_eval[["app_id", "timestamp", "health_score"]],
        ],
        ignore_index=True,
    )

    for app_id, eval_idx in df_eval.groupby("app_id").groups.items():
        tr_app = (
            df_train.loc[df_train["app_id"] == app_id, ["timestamp", "health_score"]]
            .sort_values("timestamp")
            .set_index("timestamp")["health_score"]
            .resample("1h")
            .mean()
            .interpolate(limit_direction="both")
        )
        all_app = (
            combined.loc[combined["app_id"] == app_id, ["timestamp", "health_score"]]
            .sort_values("timestamp")
            .set_index("timestamp")["health_score"]
            .resample("1h")
            .mean()
            .interpolate(limit_direction="both")
        )

        # Fit strictly on train, then run causal forward filter using fixed train params
        fit_res = ExponentialSmoothing(
            tr_app,
            trend="add",
            seasonal="add",
            seasonal_periods=24,
        ).fit(optimized=True)

        alpha = float(fit_res.params["smoothing_level"])
        beta = float(fit_res.params["smoothing_trend"])
        gamma = float(fit_res.params["smoothing_seasonal"])
        level = float(fit_res.params["initial_level"])
        trend = float(fit_res.params["initial_trend"])
        seasons = list(np.asarray(fit_res.params["initial_seasons"], dtype=float))
        m = 24

        # At completed hour idx i, store 2-hour-ahead forecast for hour (i + 2)
        y_vals = all_app.to_numpy(dtype=float)
        idx_hours = all_app.index
        fc_by_target_hour: dict[pd.Timestamp, float] = {}

        for i in range(len(y_vals)):
            s_cur = seasons[i % m]
            prev_level = level
            level = alpha * (y_vals[i] - s_cur) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * trend
            seasons[i % m] = gamma * (y_vals[i] - level) + (1.0 - gamma) * s_cur

            target_hr = idx_hours[i] + pd.Timedelta(hours=2)
            s_target = seasons[(i + 2) % m]
            fc_by_target_hour[target_hr] = level + 2.0 * trend + s_target

        hourly_fc = pd.Series(fc_by_target_hour)
        eval_ts = pd.to_datetime(df_eval.loc[eval_idx, "timestamp"], utc=True)
        target_hours = eval_ts.dt.floor("1h") + pd.Timedelta(hours=1)
        mapped = target_hours.map(hourly_fc).fillna(float(tr_app.mean())).to_numpy(dtype=float)
        eval_pos = df_eval.index.get_indexer(list(eval_idx))
        preds[eval_pos] = np.clip(mapped, 0.0, 100.0)

    _ = time.perf_counter() - t0
    return preds


def _bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Any,
    n_boot: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2 and metric_fn in (average_precision_score, roc_auc_score):
            continue
        vals.append(float(metric_fn(yt, ys)))
    if not vals:
        v = float(metric_fn(y_true, y_score))
        return v, v
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def tune_f2_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Tune alert threshold on validation set maximizing F2-score (recall-weighted)."""
    best_thr = 0.5
    best_f2 = -1.0
    for thr in np.arange(0.15, 0.901, 0.025):
        preds = (probs_val >= thr).astype(int)
        prec = precision_score(y_val, preds, zero_division=0)
        f2 = fbeta_score(y_val, preds, beta=2.0, zero_division=0)
        if prec >= 0.25 and f2 > best_f2:
            best_f2 = float(f2)
            best_thr = float(thr)
    if best_f2 < 0.0:
        for thr in np.arange(0.15, 0.901, 0.025):
            preds = (probs_val >= thr).astype(int)
            f2 = fbeta_score(y_val, preds, beta=2.0, zero_division=0)
            if f2 > best_f2:
                best_f2 = float(f2)
                best_thr = float(thr)
    return round(best_thr, 3)


def evaluate_classifier_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    with_ci: bool = True,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    out: dict[str, Any] = {
        "threshold": round(float(threshold), 3),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    if with_ci:
        out["pr_auc_ci95"] = list(_bootstrap_ci(y_true, probs, average_precision_score))
        out["roc_auc_ci95"] = list(_bootstrap_ci(y_true, probs, roc_auc_score))
    prob_true, prob_pred = calibration_curve(y_true, np.clip(probs, 0.0, 1.0), n_bins=8, strategy="uniform")
    out["calibration_curve"] = {
        "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
        "fraction_of_positives": [round(float(x), 4) for x in prob_true],
    }
    return out


def evaluate_regressor_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    with_ci: bool = True,
) -> dict[str, Any]:
    resid = y_true - y_pred
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    out: dict[str, Any] = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "residual_q05": round(float(np.percentile(resid, 5)), 3),
        "residual_q50": round(float(np.percentile(resid, 50)), 3),
        "residual_q95": round(float(np.percentile(resid, 95)), 3),
    }
    if with_ci:
        out["mae_ci95"] = list(_bootstrap_ci(y_true, y_pred, mean_absolute_error))
        out["rmse_ci95"] = list(_bootstrap_ci(y_true, y_pred, root_mean_squared_error))
    return out


def compute_slice_metrics(
    df_scored: pd.DataFrame,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compute held-out test metrics sliced by app_id and infra_type."""
    slices: dict[str, dict[str, Any]] = {"by_app": {}, "by_infra": {}}
    for col, bucket in (("app_id", "by_app"), ("infra_type", "by_infra")):
        for key, g in df_scored.groupby(col):
            y_c = g[TARGET_OUTAGE_COL].to_numpy(dtype=int)
            p_c = g["outage_prob_60m"].to_numpy(dtype=float)
            y_r = g[TARGET_HEALTH_COL].to_numpy(dtype=float)
            p_r = g["predicted_health_60m"].to_numpy(dtype=float)
            clf_m = evaluate_classifier_metrics(y_c, p_c, threshold=threshold, with_ci=False)
            reg_m = evaluate_regressor_metrics(y_r, p_r, with_ci=False)
            slices[bucket][str(key)] = {
                "rows": int(len(g)),
                "outage_positive_rows": int(y_c.sum()),
                "pr_auc": clf_m["pr_auc"],
                "roc_auc": clf_m["roc_auc"],
                "recall": clf_m["recall"],
                "precision": clf_m["precision"],
                "f1": clf_m["f1"],
                "f2": clf_m["f2"],
                "health_mae": reg_m["mae"],
                "health_rmse": reg_m["rmse"],
                "health_r2": reg_m["r2"],
            }
    return slices


def evaluate_incident_lead_time(
    df_scored: pd.DataFrame,
    df_incidents: pd.DataFrame,
    lookback_minutes: int = 120,
) -> dict[str, Any]:
    """Check whether outage alerts fire before ground-truth test incidents begin."""
    test_min = df_scored["timestamp"].min()
    test_max = df_scored["timestamp"].max()
    test_incs = df_incidents[
        (df_incidents["start_time"] >= test_min) & (df_incidents["start_time"] <= test_max)
    ].copy()

    details: list[dict[str, Any]] = []
    lead_times: list[float] = []
    detected = 0

    for _, inc in test_incs.iterrows():
        start_t = pd.Timestamp(inc["start_time"])
        win_start = start_t - pd.Timedelta(minutes=lookback_minutes)
        sub = df_scored[
            (df_scored["app_id"] == inc["app_id"])
            & (df_scored["timestamp"] >= win_start)
            & (df_scored["timestamp"] < start_t)
            & (df_scored["outage_alert"] == 1)
        ].sort_values("timestamp")
        if not sub.empty:
            first_alert = pd.Timestamp(sub["timestamp"].iloc[0])
            lead_min = float((start_t - first_alert).total_seconds() / 60.0)
            detected += 1
            lead_times.append(lead_min)
            details.append(
                {
                    "incident_id": inc["incident_id"],
                    "app_id": inc["app_id"],
                    "root_cause": inc["root_cause"],
                    "start_time": str(start_t),
                    "detected_early": True,
                    "lead_minutes": round(lead_min, 1),
                }
            )
        else:
            details.append(
                {
                    "incident_id": inc["incident_id"],
                    "app_id": inc["app_id"],
                    "root_cause": inc["root_cause"],
                    "start_time": str(start_t),
                    "detected_early": False,
                    "lead_minutes": None,
                }
            )

    n_inc = int(len(test_incs))
    return {
        "n_test_incidents": n_inc,
        "detected_before_start": detected,
        "early_detection_rate": round(detected / max(n_inc, 1), 4),
        "median_lead_minutes": round(float(np.median(lead_times)), 1) if lead_times else 0.0,
        "mean_lead_minutes": round(float(np.mean(lead_times)), 1) if lead_times else 0.0,
        "min_lead_minutes": round(float(np.min(lead_times)), 1) if lead_times else 0.0,
        "max_lead_minutes": round(float(np.max(lead_times)), 1) if lead_times else 0.0,
        "incidents": details,
    }


def _build_classifier_candidates(
    numeric_cols: list[str],
    cat_cols: list[str],
) -> dict[str, Pipeline]:
    return {
        "naive_prior": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                ("clf", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        alpha=2.0,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=10,
                        min_samples_leaf=15,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def _build_regressor_candidates(
    numeric_cols: list[str],
    cat_cols: list[str],
) -> dict[str, Any]:
    return {
        "persistence_baseline": PersistenceHealthForecaster(),
        "ridge_regression": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=True)),
                ("reg", Ridge(alpha=10.0)),
            ]
        ),
        "hist_gradient_boosting_reg": Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_iter=250,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def run_training_pipeline(
    data_dir: Path | str = DATA_DIR,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Execute end-to-end data cleaning, feature engineering, model comparison, and export."""
    d_dir = Path(data_dir)
    a_dir = Path(artifacts_dir)
    a_dir.mkdir(parents=True, exist_ok=True)

    df_metrics_raw = pd.read_parquet(d_dir / "otel_metrics.parquet")
    df_logs_raw = pd.read_parquet(d_dir / "otel_logs.parquet")
    df_incidents = pd.read_parquet(d_dir / "incidents.parquet")
    df_incidents["start_time"] = pd.to_datetime(df_incidents["start_time"], utc=True)

    df_clean, quality_report = audit_and_clean_metrics(df_metrics_raw)
    df_logs_agg = aggregate_otel_logs(df_logs_raw, freq="5min")
    df_feat, all_feature_cols, feat_meta = build_features(df_clean, df_logs_agg, include_targets=True)
    _, numeric_cols, cat_cols = get_feature_columns()

    df_train, df_val, df_test, split_info = chronological_split(df_feat)
    ts_diagnostics = run_timeseries_diagnostics(df_train)

    X_train, y_train_clf, y_train_reg = (
        df_train[all_feature_cols],
        df_train[TARGET_OUTAGE_COL].to_numpy(dtype=int),
        df_train[TARGET_HEALTH_COL].to_numpy(dtype=float),
    )
    X_val, y_val_clf, y_val_reg = (
        df_val[all_feature_cols],
        df_val[TARGET_OUTAGE_COL].to_numpy(dtype=int),
        df_val[TARGET_HEALTH_COL].to_numpy(dtype=float),
    )
    X_test, y_test_clf, y_test_reg = (
        df_test[all_feature_cols],
        df_test[TARGET_OUTAGE_COL].to_numpy(dtype=int),
        df_test[TARGET_HEALTH_COL].to_numpy(dtype=float),
    )

    # 1. Compare Outage Classifiers on Validation Set
    clf_candidates = _build_classifier_candidates(numeric_cols, cat_cols)
    clf_val_results: dict[str, dict[str, Any]] = {}
    clf_ops: dict[str, dict[str, Any]] = {}
    pre_outage_val_mask = (df_val["is_outage"] == 0).to_numpy()

    for name, pipe in clf_candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train_clf)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs_val = pipe.predict_proba(X_val)[:, 1]
        infer_ms = ((time.perf_counter() - t1) / max(len(X_val), 1)) * 1000.0 * 1000.0

        thr = 0.5 if name == "naive_prior" else tune_f2_threshold(y_val_clf, probs_val)
        metrics_full = evaluate_classifier_metrics(y_val_clf, probs_val, threshold=thr, with_ci=True)
        metrics_pre = evaluate_classifier_metrics(
            y_val_clf[pre_outage_val_mask],
            probs_val[pre_outage_val_mask],
            threshold=thr,
            with_ci=False,
        )
        metrics_full["pre_outage_subset"] = {
            "pr_auc": metrics_pre["pr_auc"],
            "roc_auc": metrics_pre["roc_auc"],
            "recall": metrics_pre["recall"],
            "precision": metrics_pre["precision"],
            "f2": metrics_pre["f2"],
        }
        clf_val_results[name] = metrics_full
        clf_ops[name] = {
            "train_time_sec": round(train_sec, 3),
            "infer_ms_per_1k": round(infer_ms, 2),
            "size_kb": round(len(dill.dumps(pipe)) / 1024.0, 1),
        }

    # Select best non-naive classifier by validation PR-AUC
    best_clf_name = max(
        [k for k in clf_val_results if k != "naive_prior"],
        key=lambda k: clf_val_results[k]["pr_auc"],
    )
    best_val_threshold = float(clf_val_results[best_clf_name]["threshold"])

    # 2. Compare Health Score Forecasters on Validation Set
    reg_candidates = _build_regressor_candidates(numeric_cols, cat_cols)
    reg_val_results: dict[str, dict[str, Any]] = {}
    reg_ops: dict[str, dict[str, Any]] = {}

    for name, est in reg_candidates.items():
        t0 = time.perf_counter()
        est.fit(X_train, y_train_reg)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds_val = np.clip(est.predict(X_val), 0.0, 100.0)
        infer_ms = ((time.perf_counter() - t1) / max(len(X_val), 1)) * 1000.0 * 1000.0

        reg_val_results[name] = evaluate_regressor_metrics(y_val_reg, preds_val, with_ci=True)
        reg_ops[name] = {
            "train_time_sec": round(train_sec, 3),
            "infer_ms_per_1k": round(infer_ms, 2),
            "size_kb": round(len(dill.dumps(est)) / 1024.0, 1),
        }

    # Add Holt-Winters time-series candidate on validation
    t0 = time.perf_counter()
    hw_val_preds = fit_and_predict_holt_winters(df_train, df_val)
    hw_sec = time.perf_counter() - t0
    reg_val_results["holt_winters_ts"] = evaluate_regressor_metrics(y_val_reg, hw_val_preds, with_ci=True)
    reg_ops["holt_winters_ts"] = {
        "train_time_sec": round(hw_sec, 3),
        "infer_ms_per_1k": round((hw_sec / max(len(df_val), 1)) * 1000.0 * 1000.0, 2),
        "size_kb": 18.0,
    }

    best_reg_name = min(
        [k for k in reg_val_results if k != "persistence_baseline"],
        key=lambda k: reg_val_results[k]["rmse"],
    )

    # 3. Permutation Importance on Validation Set (before final retrain)
    best_val_clf = clf_candidates[best_clf_name]
    perm_clf = permutation_importance(
        best_val_clf,
        X_val,
        y_val_clf,
        n_repeats=5,
        scoring="average_precision",
        random_state=42,
        n_jobs=1,
    )
    clf_imp_map = {
        col: float(val)
        for col, val in zip(all_feature_cols, perm_clf.importances_mean)
    }
    top_clf_features = [
        {"feature": k, "importance_mean": round(v, 5)}
        for k, v in sorted(clf_imp_map.items(), key=lambda kv: kv[1], reverse=True)[:20]
    ]

    best_val_reg = reg_candidates[best_reg_name]
    perm_reg = permutation_importance(
        best_val_reg,
        X_val,
        y_val_reg,
        n_repeats=5,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=1,
    )
    reg_imp_map = {
        col: float(val)
        for col, val in zip(all_feature_cols, perm_reg.importances_mean)
    }
    top_reg_features = [
        {"feature": k, "importance_mean": round(v, 5)}
        for k, v in sorted(reg_imp_map.items(), key=lambda kv: kv[1], reverse=True)[:20]
    ]

    # 4. Final Retrain on Train + Val and Evaluate on Untouched Held-Out Test Set
    df_train_val = pd.concat([df_train, df_val], ignore_index=True)
    X_tv = df_train_val[all_feature_cols]
    y_tv_clf = df_train_val[TARGET_OUTAGE_COL].to_numpy(dtype=int)
    y_tv_reg = df_train_val[TARGET_HEALTH_COL].to_numpy(dtype=float)

    final_clf = _build_classifier_candidates(numeric_cols, cat_cols)[best_clf_name]
    final_clf.fit(X_tv, y_tv_clf)

    final_reg = _build_regressor_candidates(numeric_cols, cat_cols)[best_reg_name]
    final_reg.fit(X_tv, y_tv_reg)

    # Also score test baselines for honest test comparison
    test_prior_clf = _build_classifier_candidates(numeric_cols, cat_cols)["naive_prior"].fit(X_tv, y_tv_clf)
    test_prior_probs = test_prior_clf.predict_proba(X_test)[:, 1]
    test_prior_metrics = evaluate_classifier_metrics(y_test_clf, test_prior_probs, threshold=0.5, with_ci=False)

    test_pers_reg = PersistenceHealthForecaster().fit(X_tv, y_tv_reg)
    test_pers_preds = test_pers_reg.predict(X_test)
    test_pers_metrics = evaluate_regressor_metrics(y_test_reg, test_pers_preds, with_ci=False)

    # Build training-only risk profile for local attribution & wrap in Foundry ModelAdapter
    risk_profile = build_feature_risk_profile(X_tv, y_tv_clf, clf_imp_map, top_k=25)
    adapter = PlatformHealthModelAdapter(
        outage_model=final_clf,
        health_model=final_reg,
        feature_cols=all_feature_cols,
        default_threshold=best_val_threshold,
        feature_risk_profile=risk_profile,
    )

    df_test_preds = adapter.predict(df_test, alert_threshold=best_val_threshold)
    df_test_scored = df_test.copy()
    for col in ("predicted_health_60m", "outage_prob_60m", "outage_alert", "risk_level", "top_risk_driver"):
        df_test_scored[col] = df_test_preds[col].to_numpy()

    test_clf_metrics = evaluate_classifier_metrics(
        y_test_clf,
        df_test_scored["outage_prob_60m"].to_numpy(dtype=float),
        threshold=best_val_threshold,
        with_ci=True,
    )
    pre_outage_test_mask = (df_test_scored["is_outage"] == 0).to_numpy()
    test_clf_pre = evaluate_classifier_metrics(
        y_test_clf[pre_outage_test_mask],
        df_test_scored["outage_prob_60m"].to_numpy(dtype=float)[pre_outage_test_mask],
        threshold=best_val_threshold,
        with_ci=False,
    )
    test_clf_metrics["pre_outage_subset"] = {
        "pr_auc": test_clf_pre["pr_auc"],
        "roc_auc": test_clf_pre["roc_auc"],
        "recall": test_clf_pre["recall"],
        "precision": test_clf_pre["precision"],
        "f2": test_clf_pre["f2"],
    }

    test_reg_metrics = evaluate_regressor_metrics(
        y_test_reg,
        df_test_scored["predicted_health_60m"].to_numpy(dtype=float),
        with_ci=True,
    )

    slice_metrics = compute_slice_metrics(df_test_scored, threshold=best_val_threshold)
    lead_time_report = evaluate_incident_lead_time(df_test_scored, df_incidents)

    bundle_path = adapter.save_dill(a_dir / "platform_health_bundle.dill")
    preds_path = d_dir / "predictions_test.parquet"
    df_test_scored.to_parquet(preds_path, index=False)

    report = {
        "data_quality_audit": quality_report,
        "feature_engineering": feat_meta,
        "split_info": split_info,
        "timeseries_diagnostics": ts_diagnostics,
        "validation_classifiers": clf_val_results,
        "validation_regressors": reg_val_results,
        "operational_benchmarks": {
            "classifiers": clf_ops,
            "regressors": reg_ops,
        },
        "selected_models": {
            "classifier": best_clf_name,
            "regressor": best_reg_name,
            "alert_threshold": best_val_threshold,
        },
        "test_evaluation": {
            "classifier": test_clf_metrics,
            "classifier_baseline_prior": test_prior_metrics,
            "regressor": test_reg_metrics,
            "regressor_baseline_persistence": test_pers_metrics,
            "slices": slice_metrics,
            "incident_lead_time": lead_time_report,
        },
        "explainability": {
            "top_classifier_features": top_clf_features,
            "top_regressor_features": top_reg_features,
        },
        "artifacts": {
            "bundle_path": str(bundle_path),
            "predictions_test_path": str(preds_path),
        },
    }

    report_path = a_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
