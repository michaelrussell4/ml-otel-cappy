# Porting `ml-otel-cappy` to Palantir Foundry / Maven Smart System

This guide explains how to migrate the mock OpenTelemetry (OTel) datasets, feature engineering pipeline, ML models, and `PlatformHealthModelAdapter` from this local `uv` workspace into **Palantir Foundry** or **Maven Smart System (MSS)**.

---

## 1. Mapping Local Artifacts to Foundry Assets

| Local File (`data/foundry_datasets/` & `artifacts/`) | Foundry / Maven Concept | Suggested Foundry Path / Resource |
|---|---|---|
| `ontology_applications.parquet` | Ontology Object Type (`PlatformApplication`) | `/Platform/Telemetry/Ontology/platform_applications` |
| `otel_metrics.parquet` | Input Dataset & Time Series Properties | `/Platform/Telemetry/Raw/otel_metrics` |
| `otel_logs.parquet` | Input Dataset / Log Event Object Type | `/Platform/Telemetry/Raw/otel_logs` |
| `incidents.parquet` | Ground-Truth Incident Object Type (`PlatformIncident`) | `/Platform/Telemetry/Raw/incidents` |
| `predictions_test.parquet` | Scored Output Dataset (`ApplicationHealthForecast`) | `/Platform/Telemetry/Predictions/app_health_forecasts` |
| `src/ml_otel_cappy/palantir_adapter.py` | Foundry `ModelAdapter` (`palantir_models`) | Code Workspace → Models sidebar |
| `notebooks/01_platform_health_and_outage_forecasting.ipynb` | Foundry **Code Workspace** (JupyterLab) | `/Platform/Telemetry/Workspaces/outage_forecasting` |

---

## 2. Step-by-Step Porting Workflow

### Step 1: Ingest OTel Datasets into Foundry
In production, your Linux VMs (Docker hosts and systemd-timer VMs) and Kubernetes clusters run an **OpenTelemetry Collector** (`docker_stats`, `kubeletstats`, `hostmetrics`, and `filelog` receivers) exporting to your Foundry ingress pipeline (Kafka / Foundry Streaming / REST Data Connection).
1. Upload or stream the 4 Parquet schemas into Foundry datasets matching the column contracts in `src/ml_otel_cappy/schemas.py`.
2. In **Ontology Manager**, register:
   - **`PlatformApplication`** (`primaryKey`: `app_id`, `titleKey`: `display_name`, properties: `infra_type`, `os_type`, `host_name`, `k8s_cluster_name`, `sla_target_pct`).
   - **`PlatformIncident`** (`primaryKey`: `incident_id`, linked many-to-one to `PlatformApplication` via `app_id`).
   - Attach **Time Series Properties** on `PlatformApplication` backed by `otel_metrics` (e.g., `health_score`, `system_cpu_utilization`, `system_memory_utilization`).

### Step 2: Port Feature Engineering into Pipeline Builder or Code Repositories
Copy the deterministic transformations from `src/ml_otel_cappy/features.py` into a Foundry **Python Transform** (`transforms.api`):

```python
from transforms.api import transform_pandas, Input, Output
from ml_otel_cappy.features import audit_and_clean_metrics, aggregate_otel_logs, build_features

@transform_pandas(
    Output("/Platform/Telemetry/Curated/otel_features"),
    metrics=Input("/Platform/Telemetry/Raw/otel_metrics"),
    logs=Input("/Platform/Telemetry/Raw/otel_logs"),
)
def compute_otel_features(metrics, logs):
    df_clean, _ = audit_and_clean_metrics(metrics)
    df_logs_agg = aggregate_otel_logs(logs, freq="5min")
    df_feat, _, _ = build_features(df_clean, df_logs_agg, include_targets=True)
    return df_feat
```

All rolling windows and lags in `build_features()` are strictly causal (backward-looking only), so the exact same code works identically in batch training transforms and live scoring transforms.

### Step 3: Publish the Model in a Foundry Code Workspace
`src/ml_otel_cappy/palantir_adapter.py` is already written to detect `palantir_models` automatically:
- Locally, it uses a lightweight compatibility shim so unit tests and Streamlit can run without Foundry credentials.
- Inside a Foundry **Code Workspace** where `palantir_models` is installed, `PlatformHealthModelAdapter` inherits directly from `palantir_models.ModelAdapter` and uses `@pm.auto_serialize` + `DillSerializer`.

Inside your Foundry Jupyter notebook:

```python
import palantir_models as pm
from ml_otel_cappy.palantir_adapter import PlatformHealthModelAdapter

# 1. Load your trained adapter (or train inside the Code Workspace)
adapter = PlatformHealthModelAdapter.load_dill("artifacts/platform_health_bundle.dill")

# 2. Publish to the Foundry Model asset created in the Code Workspace sidebar
# (Replace `outage_health_forecaster` with the model reference from the Models sidebar)
outage_health_forecaster.publish(model_adapter=adapter)
```

### Step 4: Modeling Objective, Live Deployment & Ontology Writeback
1. Create a **Modeling Objective** in Foundry and import the published `outage_health_forecaster` model version.
2. Run batch evaluation against your held-out Foundry evaluation dataset to verify PR-AUC, F2-score, and RMSE gates before promotion.
3. Deploy a **Live Deployment** (for real-time `predict()` API calls from Workshop / Actions) or schedule a **Batch Inference Transform** (`ModelInput`) writing `predicted_health_60m`, `outage_prob_60m`, `outage_alert`, `risk_level`, and `top_risk_driver` back to `ApplicationHealthForecast`.
4. To accept Ontology Objects/Object Sets directly instead of a flat Pandas DataFrame, adapt `ONTOLOGY_ADAPTER_REFERENCE` in `src/ml_otel_cappy/palantir_adapter.py` using `pm.Object(PlatformApplication)` and `pm.ObjectSet(...)`.

### Step 5: Build the Leadership Ops Console in Workshop + Quiver
The local Streamlit dashboard (`app/dashboard.py`) mirrors the exact layout to replicate in **Foundry Workshop**:
- **Object Table**: `PlatformApplication` object set joined with latest `risk_level`, `outage_prob_60m`, `predicted_health_60m`, and `top_risk_driver`.
- **Metric Cards**: Fleet Availability (%), Apps Meeting SLA, Mean 60m Health Forecast, Active Warnings.
- **Embedded Quiver Analysis**: Time series overlay of `health_score` vs `predicted_health_60m` + incident marker bands.
- **Object View Log Table**: Filtered `OtelLogEvent` records for the selected application and severity (`WARN`/`ERROR`/`FATAL`).
