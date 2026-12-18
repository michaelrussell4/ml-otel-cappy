"""Palantir Foundry / Maven Smart System ModelAdapter for platform health & outage forecasting.

Uses the real `palantir_models` SDK when executed inside a Palantir Foundry Code
Workspace or Modeling Objective, and provides a lightweight local compatibility shim
when executed outside Foundry for unit testing and Streamlit simulation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dill
import numpy as np
import pandas as pd

from ml_otel_cappy.features import get_feature_columns
from ml_otel_cappy.schemas import CATEGORICAL_FEATURE_COLS

try:
    import palantir_models as pm  # type: ignore[import-not-found]
    from palantir_models.serializers import DillSerializer  # type: ignore[import-not-found]

    HAS_PALANTIR_MODELS = True
except ImportError:
    HAS_PALANTIR_MODELS = False

    class _LocalSerializer:
        pass

    class DillSerializer(_LocalSerializer):
        """Local stand-in for palantir_models.serializers.DillSerializer."""

    class _LocalPandasContract:
        def __init__(self, columns: list[tuple[str, type]]) -> None:
            self.columns = columns

    class _LocalParameterContract:
        def __init__(self, param_type: type, default: Any = None) -> None:
            self.param_type = param_type
            self.default = default

    class _LocalModelAdapter:
        """Local stand-in for palantir_models.ModelAdapter."""

    class _LocalPalantirModelsModule:
        ModelAdapter = _LocalModelAdapter
        Pandas = _LocalPandasContract
        Parameter = _LocalParameterContract

        @staticmethod
        def auto_serialize(**_serializers: Any):
            def _decorator(fn):
                return fn

            return _decorator

    pm = _LocalPalantirModelsModule()


def build_feature_risk_profile(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    importances: dict[str, float],
    top_k: int = 25,
) -> dict[str, dict[str, float]]:
    """Build a training-only statistical risk profile for fast local risk attribution.

    Each profiled numeric feature records:
    - mean, std (from training set only)
    - importance (from permutation importance)
    - risk_sign (+1.0 if higher values associate with outages, -1.0 if lower values do)
    """
    y_arr = np.asarray(y_train, dtype=float)
    ranked_feats = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    profile: dict[str, dict[str, float]] = {}

    for feat, imp in ranked_feats:
        if feat not in X_train.columns or feat in CATEGORICAL_FEATURE_COLS:
            continue
        vals = pd.to_numeric(X_train[feat], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(vals)
        if valid.sum() < 10:
            continue
        v_valid = vals[valid]
        y_valid = y_arr[valid]
        mean = float(np.mean(v_valid))
        std = float(np.std(v_valid))
        if std < 1e-6:
            continue
        # Correlation sign with outage target
        v_centered = v_valid - mean
        y_centered = y_valid - float(np.mean(y_valid))
        denom = float(np.sqrt(np.sum(v_centered**2) * np.sum(y_centered**2)))
        corr = float(np.sum(v_centered * y_centered) / denom) if denom > 1e-12 else 0.0
        risk_sign = -1.0 if corr < 0 else 1.0
        profile[feat] = {
            "mean": mean,
            "std": std,
            "importance": float(max(imp, 1e-4)),
            "risk_sign": risk_sign,
        }
        if len(profile) >= top_k:
            break

    return profile


def compute_top_risk_drivers(
    df: pd.DataFrame,
    feature_risk_profile: dict[str, dict[str, float]] | None,
) -> list[str]:
    """Compute per-row human-readable risk driver strings using the training risk profile."""
    n = len(df)
    if not feature_risk_profile or n == 0:
        return ["baseline_nominal (0.0σ)"] * n

    feats = [f for f in feature_risk_profile if f in df.columns]
    if not feats:
        return ["baseline_nominal (0.0σ)"] * n

    n_feats = len(feats)
    z_mat = np.zeros((n, n_feats), dtype=float)
    contrib_mat = np.zeros((n, n_feats), dtype=float)

    for j, feat in enumerate(feats):
        stats = feature_risk_profile[feat]
        vals = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
        z = np.where(
            np.isfinite(vals),
            (vals - stats["mean"]) / max(stats["std"], 1e-6),
            0.0,
        )
        z_mat[:, j] = z
        contrib_mat[:, j] = stats["importance"] * stats["risk_sign"] * z

    drivers: list[str] = []
    for i in range(n):
        row_c = contrib_mat[i]
        pos_idx = int(np.argmax(row_c))
        if row_c[pos_idx] > 0.0:
            idx = pos_idx
        else:
            idx = int(np.argmax(np.abs(row_c)))
        z_val = float(z_mat[i, idx])
        drivers.append(f"{feats[idx]} ({z_val:+.1f}σ)")
    return drivers


class PlatformHealthModelAdapter(pm.ModelAdapter):
    """Dual-output Foundry ModelAdapter for 60m outage probability & health score."""

    @pm.auto_serialize(
        outage_model=DillSerializer(),
        health_model=DillSerializer(),
        feature_cols=DillSerializer(),
        default_threshold=DillSerializer(),
        feature_risk_profile=DillSerializer(),
    )
    def __init__(
        self,
        outage_model: Any,
        health_model: Any,
        feature_cols: list[str] | None = None,
        default_threshold: float = 0.5,
        feature_risk_profile: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.outage_model = outage_model
        self.health_model = health_model
        if feature_cols is None:
            all_cols, _, _ = get_feature_columns()
            self.feature_cols = all_cols
        else:
            self.feature_cols = list(feature_cols)
        self.default_threshold = float(default_threshold)
        self.feature_risk_profile = feature_risk_profile or {}

    @classmethod
    def api(cls) -> tuple[dict[str, Any], dict[str, Any]]:
        """Define the strict Foundry input/output contract."""
        all_cols, _, cat_cols = get_feature_columns()
        in_columns: list[tuple[str, type]] = [
            ("timestamp", str),
            ("app_id", str),
        ]
        seen = {"timestamp", "app_id"}
        for col in all_cols:
            if col in seen:
                continue
            seen.add(col)
            col_type = str if col in cat_cols else float
            in_columns.append((col, col_type))

        inputs = {
            "df_in": pm.Pandas(columns=in_columns),
            "alert_threshold": pm.Parameter(float, default=0.5),
        }
        outputs = {
            "df_out": pm.Pandas(
                columns=[
                    ("timestamp", str),
                    ("app_id", str),
                    ("predicted_health_60m", float),
                    ("outage_prob_60m", float),
                    ("outage_alert", int),
                    ("risk_level", str),
                    ("top_risk_driver", str),
                ]
            )
        }
        return inputs, outputs

    def predict(
        self,
        df_in: pd.DataFrame,
        alert_threshold: float | None = None,
    ) -> pd.DataFrame:
        """Score incoming OTel telemetry rows and return Foundry-ready predictions."""
        thr = self.default_threshold if alert_threshold is None else float(alert_threshold)

        work = df_in.copy()
        for col in self.feature_cols:
            if col not in work.columns:
                work[col] = "unknown" if col in CATEGORICAL_FEATURE_COLS else np.nan

        X = work[self.feature_cols]
        probs = np.clip(self.outage_model.predict_proba(X)[:, 1], 0.0, 1.0)
        health_pred = np.clip(self.health_model.predict(X), 0.0, 100.0)
        alerts = (probs >= thr).astype(int)
        top_drivers = compute_top_risk_drivers(X, self.feature_risk_profile)

        risk_level = np.where(
            alerts == 1,
            "CRITICAL",
            np.where(
                (probs >= 0.5 * thr) | (health_pred < 65.0),
                "ELEVATED",
                "NORMAL",
            ),
        )

        df_out = pd.DataFrame(index=work.index)
        if "timestamp" in work.columns:
            df_out["timestamp"] = work["timestamp"]
        if "app_id" in work.columns:
            df_out["app_id"] = work["app_id"]
        df_out["predicted_health_60m"] = np.round(health_pred, 2)
        df_out["outage_prob_60m"] = np.round(probs, 4)
        df_out["outage_alert"] = alerts
        df_out["risk_level"] = risk_level
        df_out["top_risk_driver"] = top_drivers
        return df_out

    def save_dill(self, path: Path | str) -> Path:
        """Persist adapter bundle with dill for local reuse or Foundry import."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "outage_model": self.outage_model,
            "health_model": self.health_model,
            "feature_cols": self.feature_cols,
            "default_threshold": self.default_threshold,
            "feature_risk_profile": self.feature_risk_profile,
        }
        with out_path.open("wb") as f:
            dill.dump(payload, f)
        return out_path

    @classmethod
    def load_dill(cls, path: Path | str) -> PlatformHealthModelAdapter:
        """Load persisted adapter bundle from disk."""
        in_path = Path(path)
        with in_path.open("rb") as f:
            payload = dill.load(f)
        return cls(
            outage_model=payload["outage_model"],
            health_model=payload["health_model"],
            feature_cols=payload["feature_cols"],
            default_threshold=payload["default_threshold"],
            feature_risk_profile=payload.get("feature_risk_profile", {}),
        )


ONTOLOGY_ADAPTER_REFERENCE = '''
# Reference pattern for Palantir Foundry / Maven Smart System Ontology ObjectSet inference
# (Requires `ontology_sdk` generated from your Foundry Ontology inside a Code Workspace)
import palantir_models as pm
from ontology_sdk.ontology.objects import PlatformApplication
from ontology_sdk.ontology.object_sets import OtelMetricRecordObjectSet

class OntologyApplicationHealthAdapter(pm.ModelAdapter):
    @classmethod
    def api(cls):
        inputs = {
            "target_app": pm.Object(PlatformApplication),
            "recent_telemetry": pm.ObjectSet(OtelMetricRecordObjectSet),
            "alert_threshold": pm.Parameter(float, default=0.5),
        }
        outputs = {
            "predicted_health_60m": pm.Parameter(float),
            "outage_prob_60m": pm.Parameter(float),
            "risk_level": pm.Parameter(str),
        }
        return inputs, outputs
'''
