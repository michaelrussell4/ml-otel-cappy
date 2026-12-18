# `ml-otel-cappy` — Platform Health & Outage Forecasting (OTel + Palantir Foundry Porting Kit)

An end-to-end, `uv`-managed Python machine learning project simulating OpenTelemetry (OTel) metrics, logs, and incidents for five Linux platform services, training outage early-warning and health-score forecasting models, and packaging them for **Palantir Foundry / Maven Smart System** via `palantir_models.ModelAdapter`.

---

## Platform Topology (5 Linux Services)

| `app_id` | Infrastructure Type | Host / K8s Cluster | Role | SLA Target |
|---|---|---|---|---|
| `vm-builder` | `docker_vm` | `vm-builder-prod-01` | Dockerized VM builder from crew configs | 99.5% |
| `vm-user-portal` | `k8s_cluster` | `k8s-prod-a` (`k8s-a-node-01`) | User VM access & package request portal | 99.9% |
| `vm-orchestrator` | `k8s_cluster` | `k8s-prod-b` (`k8s-b-node-01`) | K8s VM lifecycle & package orchestrator | 99.8% |
| `automation-runner` | `timer_vm` | `vm-timers-prod-01` | Linux VM with `systemd` timers + Docker scripts | 99.5% |
| `artifact-pkg-store` | `docker_vm` | `vm-artifacts-prod-01` | VM images & OS package repositories | 99.9% |

---

## Quickstart (`uv`)

```powershell
# 1. Install dependencies
uv sync

# 2. Generate 30 days of mock OTel datasets + train/evaluate models + export artifacts
uv run ml-otel-cappy all

# 3. Launch the interactive Foundry Workshop-style Streamlit operations console
uv run ml-otel-cappy dashboard

# 4. Run automated tests
uv run pytest -v
```

---

## Project Layout

- `src/ml_otel_cappy/schemas.py` — Ontology application definitions and OTel metric/log schemas.
- `src/ml_otel_cappy/generator.py` — 30-day 5-minute OTel metrics, logs, and precursor/incident simulator.
- `src/ml_otel_cappy/features.py` — Data quality audit/cleaning, log aggregation, strictly causal rolling/lag features, and chronological split with 60-minute embargo.
- `src/ml_otel_cappy/models.py` — Outage classifier suite (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`), health forecaster suite (Persistence, Holt-Winters, `Ridge`, `HistGradientBoostingRegressor`), ADF/seasonal diagnostics, bootstrap CIs, slice metrics, and lead-time evaluation.
- `src/ml_otel_cappy/palantir_adapter.py` — `PlatformHealthModelAdapter` compatible with `palantir_models.ModelAdapter` inside Foundry Code Workspaces.
- `notebooks/01_platform_health_and_outage_forecasting.ipynb` — Executed narrative ML notebook with diagnostics, visualizations, and Foundry verification.
- `app/dashboard.py` — Interactive 4-tab Streamlit operational console with live "What-If" inference.
- `docs/PALANTIR_FOUNDRY_PORTING.md` — Step-by-step guide to porting datasets, transforms, `ModelAdapter`, and Workshop views to Palantir Foundry / Maven Smart System.
- `tests/test_pipeline.py` — Unit, zero-leakage causality, adapter contract, and Streamlit smoke tests.
