"""Palantir Foundry Workshop-inspired Operations Console for OTel Health & Outage Forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ml_otel_cappy.generator import compute_health_score
from ml_otel_cappy.palantir_adapter import PlatformHealthModelAdapter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "foundry_datasets"
ARTIFACTS_DIR = ROOT / "artifacts"

st.set_page_config(
    page_title="Foundry OTel Fleet Health & Outage Ops Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b101b;
        color: #e6edf3;
    }
    [data-testid="stMetric"] {
        background-color: #131b2e;
        border: 1px solid #26324d;
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    apps = pd.read_parquet(DATA_DIR / "ontology_applications.parquet")
    preds = pd.read_parquet(DATA_DIR / "predictions_test.parquet")
    logs = pd.read_parquet(DATA_DIR / "otel_logs.parquet")
    incidents = pd.read_parquet(DATA_DIR / "incidents.parquet")

    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], utc=True)
    incidents["start_time"] = pd.to_datetime(incidents["start_time"], utc=True)
    incidents["end_time"] = pd.to_datetime(incidents["end_time"], utc=True)

    with (ARTIFACTS_DIR / "evaluation_report.json").open("r", encoding="utf-8") as f:
        report = json.load(f)

    return apps, preds, logs, incidents, report


@st.cache_resource(show_spinner=False)
def load_adapter() -> PlatformHealthModelAdapter:
    return PlatformHealthModelAdapter.load_dill(ARTIFACTS_DIR / "platform_health_bundle.dill")


def _compute_risk_level(probs: np.ndarray, health_pred: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(
        probs >= threshold,
        "CRITICAL",
        np.where((probs >= 0.5 * threshold) | (health_pred < 65.0), "ELEVATED", "NORMAL"),
    )


def main() -> None:
    apps_df, preds_df, logs_df, incidents_df, report = load_datasets()
    adapter = load_adapter()
    default_thr = float(report["selected_models"]["alert_threshold"])

    st.title("Foundry / Maven OTel Fleet Health & Outage Forecasting Console")
    st.caption(
        "5 Linux Platform Services (Docker VMs, Kubernetes Clusters, Systemd-Timer VM) | "
        "60-Minute Outage Early Warning & Composite Health Forecasting"
    )

    # Sidebar Controls
    st.sidebar.header("Operational Filters")
    app_ids = apps_df["app_id"].tolist()
    selected_app = st.sidebar.selectbox("Inspect Application", options=app_ids, index=0)

    min_ts = preds_df["timestamp"].min().to_pydatetime()
    max_ts = preds_df["timestamp"].max().to_pydatetime()
    start_dt, end_dt = st.sidebar.slider(
        "Evaluation Window (UTC)",
        min_value=min_ts,
        max_value=max_ts,
        value=(min_ts, max_ts),
        format="MM-DD HH:mm",
    )

    threshold = st.sidebar.slider(
        "Outage Alert Threshold",
        min_value=0.15,
        max_value=0.95,
        value=default_thr,
        step=0.025,
        help="Probability threshold for CRITICAL outage alerts (tuned on validation F2).",
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Selected Classifier:** `{report['selected_models']['classifier']}`  \n"
        f"**Selected Forecaster:** `{report['selected_models']['regressor']}`  \n"
        f"**Default Threshold:** `{default_thr:.3f}`"
    )

    # Recompute alerts dynamically for interactive threshold slider
    scored = preds_df[
        (preds_df["timestamp"] >= pd.Timestamp(start_dt))
        & (preds_df["timestamp"] <= pd.Timestamp(end_dt))
    ].copy()
    if scored.empty:
        scored = preds_df.copy()

    probs_arr = scored["outage_prob_60m"].to_numpy(dtype=float)
    health_pred_arr = scored["predicted_health_60m"].to_numpy(dtype=float)
    scored["dynamic_alert"] = (probs_arr >= threshold).astype(int)
    scored["dynamic_risk"] = _compute_risk_level(probs_arr, health_pred_arr, threshold)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Fleet Overview",
            "App Telemetry & Forecast Explorer",
            "Model Performance & Explainability",
            "Live Foundry Adapter Simulator",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE FLEET OVERVIEW
    # ------------------------------------------------------------------
    with tab1:
        availability_pct = (1.0 - float(scored["is_outage"].mean())) * 100.0
        latest_ts = scored["timestamp"].max()
        latest_snap = (
            scored[scored["timestamp"] == latest_ts]
            .merge(apps_df[["app_id", "display_name", "sla_target_pct"]], on="app_id", how="left")
            .sort_values("outage_prob_60m", ascending=False)
        )

        app_avail = scored.groupby("app_id")["is_outage"].apply(lambda s: (1.0 - s.mean()) * 100.0)
        sla_check = apps_df.set_index("app_id")["sla_target_pct"].reindex(app_avail.index)
        apps_meeting_sla = int((app_avail >= sla_check).sum())

        mean_fc_health = float(latest_snap["predicted_health_60m"].mean())
        active_warnings = int((latest_snap["dynamic_alert"] == 1).sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fleet Availability (Window)", f"{availability_pct:.2f}%")
        c2.metric("Apps Meeting SLA Target", f"{apps_meeting_sla} / {len(apps_df)}")
        c3.metric("Mean 60m Health Forecast", f"{mean_fc_health:.1f} / 100")
        c4.metric("Active Outage Warnings", f"{active_warnings} / {len(apps_df)}")

        st.subheader("Ontology `PlatformApplication` Latest Health & Risk Snapshot")
        snap_display = latest_snap[
            [
                "app_id",
                "display_name",
                "infra_type",
                "host_name",
                "k8s_cluster_name",
                "health_score",
                "predicted_health_60m",
                "outage_prob_60m",
                "dynamic_risk",
                "top_risk_driver",
            ]
        ].rename(
            columns={
                "health_score": "current_health",
                "dynamic_risk": "risk_level",
            }
        )
        st.dataframe(snap_display, use_container_width=True, hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            app_summary = (
                scored.groupby("app_id", as_index=False)
                .agg(
                    mean_health=("health_score", "mean"),
                    mean_pred_health=("predicted_health_60m", "mean"),
                    peak_outage_prob=("outage_prob_60m", "max"),
                    alert_windows=("dynamic_alert", "sum"),
                )
            )
            fig_bar = px.bar(
                app_summary,
                x="app_id",
                y=["mean_health", "mean_pred_health"],
                barmode="group",
                title="Mean Actual vs Predicted 60m Health by Application",
                template="plotly_dark",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_r:
            win_incs = incidents_df[
                (incidents_df["start_time"] >= scored["timestamp"].min())
                & (incidents_df["start_time"] <= scored["timestamp"].max())
            ].sort_values("start_time", ascending=False)
            st.markdown("**Ground-Truth Incidents in Selected Window**")
            st.dataframe(
                win_incs[
                    [
                        "incident_id",
                        "app_id",
                        "root_cause",
                        "severity",
                        "start_time",
                        "duration_minutes",
                        "precursor_minutes",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 2: APP TELEMETRY & FORECAST EXPLORER
    # ------------------------------------------------------------------
    with tab2:
        app_df = scored[scored["app_id"] == selected_app].sort_values("timestamp")
        app_meta = apps_df[apps_df["app_id"] == selected_app].iloc[0]
        st.markdown(
            f"**{app_meta['display_name']}** (`{selected_app}`) — "
            f"Infra: `{app_meta['infra_type']}` | Host: `{app_meta['host_name']}` | "
            f"SLA Target: `{app_meta['sla_target_pct']}%`"
        )

        fig_ts = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=(
                "Actual vs Predicted 60m Health Score",
                "Predicted 60m Outage Probability vs Alert Threshold",
                "Linux Resource Utilization (%)",
                "Latency (p95 ms) & HTTP Error Rate (%)",
            ),
        )

        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["health_score"], name="Actual Health", line=dict(color="#38bdf8")),
            row=1,
            col=1,
        )
        fig_ts.add_trace(
            go.Scatter(
                x=app_df["timestamp"],
                y=app_df["predicted_health_60m"],
                name="Predicted 60m Health",
                line=dict(color="#fbbf24", dash="dot"),
            ),
            row=1,
            col=1,
        )

        fig_ts.add_trace(
            go.Scatter(
                x=app_df["timestamp"],
                y=app_df["outage_prob_60m"],
                name="Outage Prob (60m)",
                line=dict(color="#f87171"),
                fill="tozeroy",
            ),
            row=2,
            col=1,
        )
        fig_ts.add_hline(y=threshold, line_dash="dash", line_color="#fb7185", row=2, col=1)

        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["system_cpu_utilization"], name="CPU %"),
            row=3,
            col=1,
        )
        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["system_memory_utilization"], name="Memory %"),
            row=3,
            col=1,
        )
        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["system_disk_utilization"], name="Disk %"),
            row=3,
            col=1,
        )

        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["http_request_latency_p95_ms"], name="p95 Latency (ms)"),
            row=4,
            col=1,
        )
        fig_ts.add_trace(
            go.Scatter(x=app_df["timestamp"], y=app_df["http_error_rate_pct"] * 100.0, name="HTTP Err % (x100)"),
            row=4,
            col=1,
        )

        app_incs = incidents_df[
            (incidents_df["app_id"] == selected_app)
            & (incidents_df["start_time"] >= app_df["timestamp"].min())
            & (incidents_df["start_time"] <= app_df["timestamp"].max())
        ]
        for _, inc in app_incs.iterrows():
            fig_ts.add_vrect(
                x0=inc["start_time"],
                x1=inc["end_time"],
                fillcolor="red",
                opacity=0.18,
                line_width=0,
            )

        fig_ts.update_layout(height=820, template="plotly_dark", legend=dict(orientation="h", y=-0.06))
        st.plotly_chart(fig_ts, use_container_width=True)

        st.subheader(f"Correlated OTel Log Stream — `{selected_app}`")
        sev_filter = st.multiselect(
            "Filter Log Severity",
            options=["INFO", "WARN", "ERROR", "FATAL"],
            default=["WARN", "ERROR", "FATAL"],
        )
        app_logs = logs_df[
            (logs_df["app_id"] == selected_app)
            & (logs_df["timestamp"] >= pd.Timestamp(start_dt))
            & (logs_df["timestamp"] <= pd.Timestamp(end_dt))
            & (logs_df["severity_text"].isin(sev_filter))
        ].sort_values("timestamp", ascending=False).head(250)
        st.dataframe(
            app_logs[
                ["timestamp", "severity_text", "container_name", "k8s_pod_name", "event_type", "body"]
            ],
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE & EXPLAINABILITY
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Validation Model Comparison (Strict Chronological Split)")
        col_c, col_r = st.columns(2)

        with col_c:
            clf_table = []
            for name, m in report["validation_classifiers"].items():
                ops = report["operational_benchmarks"]["classifiers"][name]
                clf_table.append(
                    {
                        "Model": name,
                        "PR-AUC": m["pr_auc"],
                        "95% CI": f"[{m['pr_auc_ci95'][0]:.3f}, {m['pr_auc_ci95'][1]:.3f}]",
                        "ROC-AUC": m["roc_auc"],
                        "F2": m["f2"],
                        "Recall": m["recall"],
                        "Precision": m["precision"],
                        "Infer (ms/1k)": ops["infer_ms_per_1k"],
                    }
                )
            st.markdown("**Outage Classification Candidates (Validation)**")
            st.dataframe(pd.DataFrame(clf_table), use_container_width=True, hide_index=True)

        with col_r:
            reg_table = []
            for name, m in report["validation_regressors"].items():
                ops = report["operational_benchmarks"]["regressors"][name]
                reg_table.append(
                    {
                        "Model": name,
                        "RMSE": m["rmse"],
                        "95% CI": f"[{m['rmse_ci95'][0]:.2f}, {m['rmse_ci95'][1]:.2f}]",
                        "MAE": m["mae"],
                        "R2": m["r2"],
                        "Train (s)": ops["train_time_sec"],
                        "Infer (ms/1k)": ops["infer_ms_per_1k"],
                    }
                )
            st.markdown("**60m Health Score Forecasters (Validation)**")
            st.dataframe(pd.DataFrame(reg_table), use_container_width=True, hide_index=True)

        st.subheader("Held-Out Test Performance, Early-Warning Lead Time & Slices")
        lt = report["test_evaluation"]["incident_lead_time"]
        tc = report["test_evaluation"]["classifier"]
        tr = report["test_evaluation"]["regressor"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test PR-AUC (Outage)", f"{tc['pr_auc']:.4f}")
        m2.metric("Test Pre-Outage Recall", f"{tc['pre_outage_subset']['recall'] * 100:.1f}%")
        m3.metric("Test Health RMSE", f"{tr['rmse']:.2f}")
        m4.metric(
            "Incidents Caught Early",
            f"{lt['detected_before_start']}/{lt['n_test_incidents']} ({lt['median_lead_minutes']}m med)",
        )

        s1, s2 = st.columns(2)
        with s1:
            slice_app_df = pd.DataFrame(report["test_evaluation"]["slices"]["by_app"]).T.reset_index().rename(
                columns={"index": "app_id"}
            )
            st.markdown("**Test Slice Metrics by Application**")
            st.dataframe(slice_app_df, use_container_width=True, hide_index=True)

        with s2:
            imp_df = pd.DataFrame(report["explainability"]["top_classifier_features"]).head(15).iloc[::-1]
            fig_imp = px.bar(
                imp_df,
                x="importance_mean",
                y="feature",
                orientation="h",
                title="Top 15 Global Permutation Drivers (Outage PR-AUC)",
                template="plotly_dark",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: LIVE FOUNDRY ADAPTER SIMULATOR ("WHAT-IF")
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Live Palantir `PlatformHealthModelAdapter.predict()` What-If Simulator")
        st.caption(
            "Adjust live OTel telemetry signals below to simulate pre-outage degradation and "
            "run real-time inference through `PlatformHealthModelAdapter`."
        )

        sim_app = st.selectbox("Target Ontology Application", options=app_ids, key="sim_app")
        base_row = (
            preds_df[(preds_df["app_id"] == sim_app) & (preds_df["is_outage"] == 0)]
            .dropna(subset=["system_cpu_utilization", "system_disk_iowait_pct", "http_request_latency_p95_ms"])
            .sort_values("timestamp")
            .iloc[-1]
            .copy()
        )

        sc1, sc2, sc3 = st.columns(3)
        cpu_sim = sc1.slider("CPU Utilization (%)", 5.0, 99.5, float(base_row["system_cpu_utilization"]))
        mem_sim = sc1.slider("Memory Utilization (%)", 10.0, 99.5, float(base_row["system_memory_utilization"]))
        disk_sim = sc1.slider("Disk Utilization (%)", 10.0, 99.5, float(base_row["system_disk_utilization"]))
        iowait_sim = sc2.slider("Disk IOWait (%)", 0.5, 65.0, float(base_row["system_disk_iowait_pct"]))
        lat_sim = sc2.slider("HTTP p95 Latency (ms)", 20.0, 3000.0, float(base_row["http_request_latency_p95_ms"]))
        err_sim = sc2.slider("HTTP Error Rate (%)", 0.0, 25.0, float(base_row["http_error_rate_pct"]))
        restarts_sim = sc3.slider("Container Restarts (5m)", 0, 15, int(base_row["container_restart_count"]))
        queue_sim = sc3.slider("VM Build Queue Depth", 0, 80, int(base_row["vm_build_queue_depth"]))
        warn_sim = sc3.slider("OTel WARN Logs (5m)", 0, 15, int(base_row["log_warn_count"]))
        err_log_sim = sc3.slider("OTel ERROR Logs (5m)", 0, 15, int(base_row["log_error_count"]))
        tf_sim = (
            sc3.slider("Systemd Timer Failures (5m)", 0, 15, int(base_row["systemd_timer_failures"]))
            if sim_app == "automation-runner"
            else np.nan
        )

        sim_df = pd.DataFrame([base_row])
        sim_df["system_cpu_utilization"] = cpu_sim
        sim_df["system_memory_utilization"] = mem_sim
        sim_df["system_disk_utilization"] = disk_sim
        sim_df["system_disk_iowait_pct"] = iowait_sim
        sim_df["http_request_latency_p95_ms"] = lat_sim
        sim_df["http_error_rate_pct"] = err_sim
        sim_df["container_restart_count"] = float(restarts_sim)
        sim_df["vm_build_queue_depth"] = float(queue_sim)
        sim_df["systemd_timer_failures"] = float(tf_sim) if not pd.isna(tf_sim) else np.nan
        sim_df["log_warn_count"] = float(warn_sim)
        sim_df["log_error_count"] = float(err_log_sim)

        sim_health = float(
            compute_health_score(
                cpu=np.array([cpu_sim]),
                mem=np.array([mem_sim]),
                disk=np.array([disk_sim]),
                iowait=np.array([iowait_sim]),
                latency_ms=np.array([lat_sim]),
                http_err_pct=np.array([err_sim]),
                restarts=np.array([float(restarts_sim)]),
                timer_failures=np.array([0.0 if pd.isna(tf_sim) else float(tf_sim)]),
                queue_depth=np.array([float(queue_sim)]),
            )[0]
        )
        sim_df["health_score"] = sim_health

        # Update rolling / delta features consistently with simulated shock
        for col, new_val in (
            ("system_cpu_utilization", cpu_sim),
            ("system_memory_utilization", mem_sim),
            ("system_disk_utilization", disk_sim),
            ("system_disk_iowait_pct", iowait_sim),
            ("http_request_latency_p95_ms", lat_sim),
            ("http_error_rate_pct", err_sim),
            ("health_score", sim_health),
            ("vm_build_queue_depth", float(queue_sim)),
        ):
            orig = float(base_row[col])
            delta = new_val - orig
            sim_df[f"{col}_roll30m_mean"] = float(base_row[f"{col}_roll30m_mean"]) + 0.5 * delta
            sim_df[f"{col}_roll30m_max"] = max(float(base_row[f"{col}_roll30m_max"]), new_val)
            sim_df[f"{col}_roll60m_mean"] = float(base_row[f"{col}_roll60m_mean"]) + 0.35 * delta
            sim_df[f"{col}_delta30m"] = delta
            sim_df[f"{col}_delta60m"] = delta
            sim_df[f"{col}_roll60m_std"] = max(float(base_row[f"{col}_roll60m_std"]), abs(delta) * 0.45)

        sim_df["log_warn_count_sum15m"] = float(warn_sim) * 2.0
        sim_df["log_warn_count_sum30m"] = float(warn_sim) * 3.0
        sim_df["log_warn_count_sum60m"] = float(warn_sim) * 4.0
        sim_df["log_error_count_sum15m"] = float(err_log_sim) * 2.0
        sim_df["log_error_count_sum30m"] = float(err_log_sim) * 3.0
        sim_df["log_error_count_sum60m"] = float(err_log_sim) * 4.0
        sim_df["container_restart_count_sum15m"] = float(restarts_sim) * 1.5
        sim_df["container_restart_count_sum30m"] = float(restarts_sim) * 2.0

        sim_pred = adapter.predict(sim_df, alert_threshold=threshold).iloc[0]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Simulated Current Health", f"{sim_health:.1f}")
        r2.metric("Predicted 60m Health", f"{sim_pred['predicted_health_60m']:.1f}")
        r3.metric("Outage Probability (60m)", f"{sim_pred['outage_prob_60m'] * 100:.1f}%")
        r4.metric("Foundry Risk Level", str(sim_pred["risk_level"]))
        st.info(f"**Top Risk Driver:** `{sim_pred['top_risk_driver']}`")

        with st.expander("Foundry `PlatformHealthModelAdapter.api()` Schema Contract"):
            inputs_api, outputs_api = PlatformHealthModelAdapter.api()
            st.json(
                {
                    "inputs": {
                        "df_in_columns": len(inputs_api["df_in"].columns),
                        "sample_columns": [
                            {"name": c[0], "type": c[1].__name__}
                            for c in inputs_api["df_in"].columns[:15]
                        ],
                        "alert_threshold_default": inputs_api["alert_threshold"].default,
                    },
                    "outputs": {
                        "df_out": [
                            {"name": c[0], "type": c[1].__name__}
                            for c in outputs_api["df_out"].columns
                        ]
                    },
                }
            )


if __name__ == "__main__":
    main()
