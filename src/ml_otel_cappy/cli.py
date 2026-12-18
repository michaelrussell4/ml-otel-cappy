"""CLI entrypoints for data generation, ML training, and dashboard launch."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ml_otel_cappy.generator import generate_foundry_datasets
from ml_otel_cappy.models import run_training_pipeline
from ml_otel_cappy.schemas import ARTIFACTS_DIR, DATA_DIR


def _cmd_generate(args: argparse.Namespace) -> None:
    paths = generate_foundry_datasets(
        output_dir=args.data_dir,
        days=args.days,
        seed=args.seed,
    )
    print("Generated Foundry-aligned OTel datasets:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")


def _cmd_train(args: argparse.Namespace) -> None:
    report = run_training_pipeline(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
    )
    sel = report["selected_models"]
    tc = report["test_evaluation"]["classifier"]
    tr = report["test_evaluation"]["regressor"]
    lt = report["test_evaluation"]["incident_lead_time"]
    print("\nTraining & Evaluation Complete:")
    print(f"  Selected Classifier : {sel['classifier']} (threshold={sel['alert_threshold']})")
    print(
        f"  Test Classifier     : PR-AUC={tc['pr_auc']:.4f} | ROC-AUC={tc['roc_auc']:.4f} "
        f"| F1={tc['f1']:.4f} | F2={tc['f2']:.4f} | Recall={tc['recall']:.4f}"
    )
    print(f"  Selected Regressor  : {sel['regressor']}")
    print(
        f"  Test Regressor      : RMSE={tr['rmse']:.3f} | MAE={tr['mae']:.3f} | R2={tr['r2']:.4f}"
    )
    print(
        f"  Test Lead Time      : {lt['detected_before_start']}/{lt['n_test_incidents']} incidents "
        f"detected early (median={lt['median_lead_minutes']} min)"
    )
    print(f"  Saved Bundle        : {report['artifacts']['bundle_path']}")
    print(f"  Saved Predictions   : {report['artifacts']['predictions_test_path']}")


def _cmd_dashboard(_args: argparse.Namespace) -> None:
    dash_path = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dash_path)], check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ml-otel-cappy",
        description="Mock OTel telemetry, outage forecasting ML, and Palantir Foundry adapter CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate mock OTel Parquet datasets")
    p_gen.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_gen.add_argument("--days", type=int, default=30)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=_cmd_generate)

    p_train = sub.add_parser("train", help="Train, evaluate, and export Foundry-ready ML bundle")
    p_train.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_train.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    p_train.set_defaults(func=_cmd_train)

    p_all = sub.add_parser("all", help="Generate datasets and run full training/evaluation pipeline")
    p_all.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_all.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    p_all.add_argument("--days", type=int, default=30)
    p_all.add_argument("--seed", type=int, default=42)
    p_all.set_defaults(func=lambda a: (_cmd_generate(a), _cmd_train(a)))

    p_dash = sub.add_parser("dashboard", help="Launch the interactive Streamlit operations dashboard")
    p_dash.set_defaults(func=_cmd_dashboard)

    args = parser.parse_args(argv)
    args.func(args)
