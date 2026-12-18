"""Automated tests for OTel generation, cleaning, causality, Foundry adapter, and dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from ml_otel_cappy.features import (
    aggregate_otel_logs,
    audit_and_clean_metrics,
    build_features,
    chronological_split,
)
from ml_otel_cappy.generator import generate_foundry_datasets
from ml_otel_cappy.palantir_adapter import PlatformHealthModelAdapter
from ml_otel_cappy.schemas import ARTIFACTS_DIR, DATA_DIR, PLATFORM_APPS

ROOT = Path(__file__).resolve().parents[1]


def test_generator_outputs_and_schema(tmp_path: Path) -> None:
    paths = generate_foundry_datasets(output_dir=tmp_path, days=10, seed=7)
    assert set(paths.keys()) == {
        "ontology_applications",
        "otel_metrics",
        "otel_logs",
        "incidents",
    }
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0

    apps = pd.read_parquet(paths["ontology_applications"])
    metrics = pd.read_parquet(paths["otel_metrics"])
    logs = pd.read_parquet(paths["otel_logs"])
    incidents = pd.read_parquet(paths["incidents"])

    assert len(apps) == len(PLATFORM_APPS) == 5
    assert (apps["os_type"] == "linux").all()
    assert set(metrics["app_id"].unique()) == {a["app_id"] for a in PLATFORM_APPS}
    assert (metrics["system_cpu_utilization"] > 100.0).sum() > 0
    assert (metrics["http_request_latency_p95_ms"] < 0.0).sum() > 0
    assert metrics["system_cpu_utilization"].isna().sum() > 0
    assert not logs.empty
    assert len(incidents) >= 50


def test_audit_and_clean_metrics() -> None:
    df_raw = pd.read_parquet(ROOT / DATA_DIR / "otel_metrics.parquet")
    df_clean, report = audit_and_clean_metrics(df_raw)

    assert len(df_clean) == len(df_raw)
    assert report["total_corrupt_values_sanitized"] > 0
    assert (df_clean["system_cpu_utilization"].dropna() <= 100.0).all()
    assert (df_clean["system_memory_utilization"].dropna() <= 100.0).all()
    assert (df_clean["http_request_latency_p95_ms"].dropna() >= 0.0).all()
    for flag in (
        "cpu_scrape_missing",
        "latency_scrape_missing",
        "iowait_scrape_missing",
        "timer_metric_applicable",
    ):
        assert flag in df_clean.columns
        assert set(df_clean[flag].unique()).issubset({0, 1})


def test_chronological_split_embargo() -> None:
    df_raw = pd.read_parquet(ROOT / DATA_DIR / "otel_metrics.parquet")
    df_logs = pd.read_parquet(ROOT / DATA_DIR / "otel_logs.parquet")
    df_clean, _ = audit_and_clean_metrics(df_raw)
    df_logs_agg = aggregate_otel_logs(df_logs, freq="5min")
    df_feat, _, _ = build_features(df_clean, df_logs_agg, include_targets=True)

    df_train, df_val, df_test, info = chronological_split(df_feat, embargo_minutes=60)
    assert len(df_train) > 0 and len(df_val) > 0 and len(df_test) > 0
    assert df_train["timestamp"].max() < df_val["timestamp"].min()
    assert df_val["timestamp"].max() < df_test["timestamp"].min()
    assert (df_val["timestamp"].min() - df_train["timestamp"].max()) >= pd.Timedelta(minutes=60)
    assert (df_test["timestamp"].min() - df_val["timestamp"].max()) >= pd.Timedelta(minutes=60)
    assert info["train_outage_rate"] > 0.0
    assert info["val_outage_rate"] > 0.0
    assert info["test_outage_rate"] > 0.0


def test_zero_leakage_causality() -> None:
    df_raw = pd.read_parquet(ROOT / DATA_DIR / "otel_metrics.parquet")
    df_logs = pd.read_parquet(ROOT / DATA_DIR / "otel_logs.parquet")
    df_clean, _ = audit_and_clean_metrics(df_raw)
    df_logs_agg = aggregate_otel_logs(df_logs, freq="5min")

    # Keep first 600 timestamps for one app, then corrupt everything after step 400
    sub = df_clean[df_clean["app_id"] == "vm-builder"].sort_values("timestamp").head(600).copy()
    cutoff_ts = sub["timestamp"].iloc[400]

    sub_altered = sub.copy()
    future_mask = sub_altered["timestamp"] > cutoff_ts
    sub_altered.loc[future_mask, "system_cpu_utilization"] = 99.9
    sub_altered.loc[future_mask, "system_memory_utilization"] = 99.9
    sub_altered.loc[future_mask, "health_score"] = 5.0

    feat_orig, feature_cols, _ = build_features(sub, df_logs_agg, include_targets=False)
    feat_alt, _, _ = build_features(sub_altered, df_logs_agg, include_targets=False)

    f_orig_past = feat_orig[feat_orig["timestamp"] <= cutoff_ts][feature_cols].reset_index(drop=True)
    f_alt_past = feat_alt[feat_alt["timestamp"] <= cutoff_ts][feature_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(f_orig_past, f_alt_past)


def test_palantir_adapter_contract_and_roundtrip() -> None:
    adapter = PlatformHealthModelAdapter.load_dill(ROOT / ARTIFACTS_DIR / "platform_health_bundle.dill")
    inputs_api, outputs_api = adapter.api()
    assert "df_in" in inputs_api and "alert_threshold" in inputs_api
    assert "df_out" in outputs_api

    df_test = pd.read_parquet(ROOT / DATA_DIR / "predictions_test.parquet").head(25)
    preds = adapter.predict(df_test)

    expected_cols = {
        "timestamp",
        "app_id",
        "predicted_health_60m",
        "outage_prob_60m",
        "outage_alert",
        "risk_level",
        "top_risk_driver",
    }
    assert expected_cols.issubset(set(preds.columns))
    assert len(preds) == len(df_test)
    assert ((preds["outage_prob_60m"] >= 0.0) & (preds["outage_prob_60m"] <= 1.0)).all()
    assert ((preds["predicted_health_60m"] >= 0.0) & (preds["predicted_health_60m"] <= 100.0)).all()
    assert set(preds["risk_level"].unique()).issubset({"NORMAL", "ELEVATED", "CRITICAL"})
    assert (preds["top_risk_driver"].str.len() > 0).all()


def test_models_beat_baselines() -> None:
    with (ROOT / ARTIFACTS_DIR / "evaluation_report.json").open("r", encoding="utf-8") as f:
        report = json.load(f)

    tc = report["test_evaluation"]["classifier"]
    tb = report["test_evaluation"]["classifier_baseline_prior"]
    tr = report["test_evaluation"]["regressor"]
    tp = report["test_evaluation"]["regressor_baseline_persistence"]
    lt = report["test_evaluation"]["incident_lead_time"]

    assert tc["pr_auc"] > tb["pr_auc"] + 0.30
    assert tr["rmse"] < tp["rmse"]
    assert lt["early_detection_rate"] >= 0.80


def test_streamlit_dashboard_smoke() -> None:
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py")).run(timeout=30)
    assert not at.exception
