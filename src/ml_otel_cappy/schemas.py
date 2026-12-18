"""Canonical schemas and platform topology for the mock Palantir Foundry / OTel project."""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path("data/foundry_datasets")
ARTIFACTS_DIR = Path("artifacts")

END_TIMESTAMP_UTC = "2026-12-14T12:00:00Z"
DEFAULT_DAYS = 30
FREQ_MINUTES = 5
HORIZON_STEPS = 12  # 12 * 5 min = 60 minutes

TARGET_OUTAGE_COL = "outage_within_60m"
TARGET_HEALTH_COL = "future_health_score_60m"

PLATFORM_APPS: list[dict] = [
    {
        "app_id": "vm-builder",
        "display_name": "VM Builder Service",
        "infra_type": "docker_vm",
        "os_type": "linux",
        "host_name": "vm-builder-prod-01",
        "k8s_cluster_name": None,
        "containers": [
            "builder-api",
            "packer-worker",
            "image-registry",
            "config-validator",
        ],
        "sla_target_pct": 99.5,
        "description": "Dockerized VM factory that builds crew-configured Linux VMs from specifications.",
    },
    {
        "app_id": "vm-user-portal",
        "display_name": "VM User Access Portal",
        "infra_type": "k8s_cluster",
        "os_type": "linux",
        "host_name": "k8s-a-node-01",
        "k8s_cluster_name": "k8s-prod-a",
        "containers": [
            "portal-web",
            "session-broker",
            "pkg-catalog-api",
        ],
        "sla_target_pct": 99.9,
        "description": "Kubernetes-hosted user portal for accessing provisioned VMs and requesting packages.",
    },
    {
        "app_id": "vm-orchestrator",
        "display_name": "VM Lifecycle & Package Orchestrator",
        "infra_type": "k8s_cluster",
        "os_type": "linux",
        "host_name": "k8s-b-node-01",
        "k8s_cluster_name": "k8s-prod-b",
        "containers": [
            "vm-scheduler",
            "pkg-installer-controller",
            "telemetry-ingestor",
        ],
        "sla_target_pct": 99.8,
        "description": "Kubernetes control plane orchestrating VM lifecycle state and package installations.",
    },
    {
        "app_id": "automation-runner",
        "display_name": "Linux Timer & Script Runner",
        "infra_type": "timer_vm",
        "os_type": "linux",
        "host_name": "vm-timers-prod-01",
        "k8s_cluster_name": None,
        "containers": [
            "repo-sync-worker",
            "vm-reaper-cron",
            "patch-orchestrator",
        ],
        "sla_target_pct": 99.5,
        "description": "Linux VM running systemd timers and Dockerized maintenance & sync scripts.",
    },
    {
        "app_id": "artifact-pkg-store",
        "display_name": "Artifact & Package Store",
        "infra_type": "docker_vm",
        "os_type": "linux",
        "host_name": "vm-artifacts-prod-01",
        "k8s_cluster_name": None,
        "containers": [
            "nginx-repo-proxy",
            "minio-image-store",
            "postgres-metadata",
        ],
        "sla_target_pct": 99.9,
        "description": "Docker VM hosting golden VM images, OS package mirrors, and build metadata.",
    },
]

APP_BY_ID: dict[str, dict] = {app["app_id"]: app for app in PLATFORM_APPS}

RAW_METRIC_COLS: list[str] = [
    "system_cpu_utilization",
    "system_memory_utilization",
    "system_disk_utilization",
    "system_disk_iowait_pct",
    "system_load_1m",
    "system_network_error_rate",
    "container_restart_count",
    "systemd_timer_failures",
    "http_request_latency_p95_ms",
    "http_error_rate_pct",
    "vm_build_queue_depth",
    "active_containers",
]

LOG_SEVERITY_NUMBERS: dict[str, int] = {
    "INFO": 9,
    "WARN": 13,
    "ERROR": 17,
    "FATAL": 21,
}

METRIC_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "system_cpu_utilization": (0.0, 100.0),
    "system_memory_utilization": (0.0, 100.0),
    "system_disk_utilization": (0.0, 100.0),
    "system_disk_iowait_pct": (0.0, 100.0),
    "system_load_1m": (0.0, 64.0),
    "system_network_error_rate": (0.0, 100.0),
    "container_restart_count": (0.0, 200.0),
    "systemd_timer_failures": (0.0, 200.0),
    "http_request_latency_p95_ms": (0.0, 60000.0),
    "http_error_rate_pct": (0.0, 100.0),
    "vm_build_queue_depth": (0.0, 500.0),
    "active_containers": (0.0, 500.0),
}

CATEGORICAL_FEATURE_COLS: list[str] = ["app_id", "infra_type"]
