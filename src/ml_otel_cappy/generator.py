"""Realistic OpenTelemetry (OTel) metrics, logs, and incident generator.

Simulates 5 Linux platform applications running across Docker VMs, Kubernetes
clusters, and a systemd-timer + Docker VM, outputting Parquet tables aligned
with Palantir Foundry Datasets and Ontology Object Types.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ml_otel_cappy.schemas import (
    DATA_DIR,
    DEFAULT_DAYS,
    END_TIMESTAMP_UTC,
    FREQ_MINUTES,
    LOG_SEVERITY_NUMBERS,
    PLATFORM_APPS,
)

# Root-cause incident archetypes mapped to infrastructure types
INFRA_ARCHETYPES: dict[str, list[str]] = {
    "docker_vm": ["memory_leak_oom", "disk_saturation_iowait", "build_queue_cascade"],
    "k8s_cluster": ["k8s_crashloop_eviction", "memory_leak_oom", "build_queue_cascade"],
    "timer_vm": ["systemd_timer_pileup", "disk_saturation_iowait", "memory_leak_oom"],
}

APP_BASELINES: dict[str, dict[str, float]] = {
    "vm-builder": {
        "cpu": 38.0,
        "mem": 52.0,
        "disk": 48.0,
        "iowait": 4.2,
        "load": 2.4,
        "net_err": 0.12,
        "latency": 165.0,
        "http_err": 0.25,
        "queue": 6.0,
        "containers": 14.0,
    },
    "vm-user-portal": {
        "cpu": 34.0,
        "mem": 49.0,
        "disk": 36.0,
        "iowait": 2.1,
        "load": 1.9,
        "net_err": 0.10,
        "latency": 115.0,
        "http_err": 0.18,
        "queue": 3.0,
        "containers": 18.0,
    },
    "vm-orchestrator": {
        "cpu": 31.0,
        "mem": 46.0,
        "disk": 34.0,
        "iowait": 2.4,
        "load": 1.7,
        "net_err": 0.09,
        "latency": 135.0,
        "http_err": 0.20,
        "queue": 4.5,
        "containers": 16.0,
    },
    "automation-runner": {
        "cpu": 29.0,
        "mem": 44.0,
        "disk": 43.0,
        "iowait": 3.6,
        "load": 1.8,
        "net_err": 0.11,
        "latency": 95.0,
        "http_err": 0.15,
        "queue": 2.0,
        "containers": 11.0,
    },
    "artifact-pkg-store": {
        "cpu": 27.0,
        "mem": 54.0,
        "disk": 58.0,
        "iowait": 5.0,
        "load": 1.6,
        "net_err": 0.08,
        "latency": 105.0,
        "http_err": 0.14,
        "queue": 1.5,
        "containers": 10.0,
    },
}


def _ar1_noise(rng: np.random.Generator, n: int, phi: float, scale: float) -> np.ndarray:
    eps = rng.normal(0.0, scale, size=n)
    out = np.zeros(n, dtype=float)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def compute_health_score(
    cpu: np.ndarray,
    mem: np.ndarray,
    disk: np.ndarray,
    iowait: np.ndarray,
    latency_ms: np.ndarray,
    http_err_pct: np.ndarray,
    restarts: np.ndarray,
    timer_failures: np.ndarray,
    queue_depth: np.ndarray,
) -> np.ndarray:
    """Compute composite 0-100 health score from normalized OTel signals."""
    cpu_pen = np.clip((cpu - 55.0) / 45.0, 0.0, 1.0) * 18.0
    mem_pen = np.clip((mem - 62.0) / 38.0, 0.0, 1.0) * 24.0
    disk_pen = np.clip((disk - 72.0) / 28.0, 0.0, 1.0) * 16.0
    iowait_pen = np.clip((iowait - 10.0) / 35.0, 0.0, 1.0) * 12.0
    lat_pen = np.clip((latency_ms - 250.0) / 1400.0, 0.0, 1.0) * 18.0
    err_pen = np.clip((http_err_pct - 0.8) / 8.0, 0.0, 1.0) * 28.0
    restart_pen = np.clip(restarts / 4.0, 0.0, 1.0) * 20.0
    tf_safe = np.nan_to_num(timer_failures, nan=0.0)
    timer_pen = np.clip(tf_safe / 4.0, 0.0, 1.0) * 16.0
    queue_pen = np.clip((queue_depth - 14.0) / 35.0, 0.0, 1.0) * 10.0

    score = 100.0 - (
        cpu_pen
        + mem_pen
        + disk_pen
        + iowait_pen
        + lat_pen
        + err_pen
        + restart_pen
        + timer_pen
        + queue_pen
    )
    return np.clip(score, 0.0, 100.0)


def _deterministic_id(seed_str: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_DNS, seed_str).hex[:16]


def _make_log_message(
    archetype: str | None,
    phase: str,
    app_id: str,
    container: str,
    rng: np.random.Generator,
) -> tuple[str, str, str]:
    """Return (severity_text, event_type, body) for a simulated OTel log record."""
    if phase == "baseline":
        templates = [
            ("INFO", "health_check", f"[{container}] liveness probe ok status=200"),
            ("INFO", "telemetry_flush", f"[{container}] otlp metrics batch exported"),
            ("INFO", "vm_heartbeat", f"[{app_id}] worker pool steady active_tasks={int(rng.integers(1, 8))}"),
        ]
        return templates[int(rng.integers(0, len(templates)))]

    if phase == "blip":
        return (
            "WARN",
            "transient_spike",
            f"[{container}] short burst latency/cpu spike observed, autoscaler absorbing load",
        )

    if phase == "precursor":
        if archetype == "memory_leak_oom":
            return (
                "WARN",
                "memory_pressure",
                f"[{container}] cgroup memory utilization exceeding soft limit; GC pause increasing",
            )
        if archetype == "disk_saturation_iowait":
            return (
                "WARN",
                "disk_iowait_high",
                f"[{container}] block device iowait elevated; /var/lib/vm-images disk usage climbing",
            )
        if archetype == "build_queue_cascade":
            return (
                "WARN",
                "queue_backlog",
                f"[{container}] vm_build_queue_depth growing; upstream request latency p95 degraded",
            )
        if archetype == "systemd_timer_pileup":
            return (
                "WARN",
                "systemd_timer_lag",
                f"[{container}] systemd timer execution overrun; overlapping cron containers queued",
            )
        return (
            "WARN",
            "kubelet_pod_restart",
            f"[{container}] kubelet Readiness probe failed; pod restart backoff scheduled",
        )

    # Active outage
    if archetype == "memory_leak_oom":
        return (
            "FATAL" if rng.random() < 0.45 else "ERROR",
            "oom_killed",
            f"[{container}] kernel: Out of memory: Killed process in cgroup ({app_id}); exit code 137",
        )
    if archetype == "disk_saturation_iowait":
        return (
            "FATAL" if rng.random() < 0.4 else "ERROR",
            "disk_full_io_error",
            f"[{container}] ENOSPC / I/O timeout writing VM rootfs layer on {app_id}",
        )
    if archetype == "build_queue_cascade":
        return (
            "FATAL" if rng.random() < 0.35 else "ERROR",
            "service_503_cascade",
            f"[{container}] worker pool exhausted; HTTP 503 returning to crew VM build requests",
        )
    if archetype == "systemd_timer_pileup":
        return (
            "FATAL" if rng.random() < 0.4 else "ERROR",
            "systemd_unit_failed",
            f"[{container}] systemd unit failed with result 'timeout'; host load saturated",
        )
    return (
        "FATAL" if rng.random() < 0.45 else "ERROR",
        "crashloop_backoff",
        f"[{container}] pod entered CrashLoopBackOff; node eviction / endpoint unavailable",
    )


def generate_foundry_datasets(
    output_dir: Path | str = DATA_DIR,
    days: int = DEFAULT_DAYS,
    freq_minutes: int = FREQ_MINUTES,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate 4 Foundry-aligned Parquet datasets for the 5 Linux platform apps."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    steps_per_day = int((24 * 60) // freq_minutes)
    n_steps = days * steps_per_day
    end_ts = pd.Timestamp(END_TIMESTAMP_UTC)
    timestamps = pd.date_range(
        end=end_ts,
        periods=n_steps,
        freq=f"{freq_minutes}min",
        tz="UTC",
    )

    hour_frac = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    dow = timestamps.dayofweek.to_numpy()
    diurnal = 0.5 * (1.0 + np.sin(2.0 * np.pi * (hour_frac - 7.5) / 24.0))
    weekday_boost = np.where(dow < 5, 1.0, 0.55)
    traffic_wave = diurnal * weekday_boost

    # Anchor incident centers safely inside Train (0..5183), Val (5184..6911), Test (6912..8639)
    # Scaled proportionally if days != 30
    scale = n_steps / 8640.0
    base_centers = [
        420, 1120, 1840, 2580, 3360, 4120, 4760,  # Train (7 incidents)
        5520, 6340,                               # Val   (2 incidents)
        7320, 8080,                               # Test  (2 incidents)
    ]
    base_centers = [int(round(c * scale)) for c in base_centers]

    app_rows: list[dict] = []
    metric_frames: list[pd.DataFrame] = []
    incident_rows: list[dict] = []
    log_records: list[dict] = []

    incident_counter = 1

    for app_idx, app in enumerate(PLATFORM_APPS):
        app_id = app["app_id"]
        infra_type = app["infra_type"]
        host_name = app["host_name"]
        k8s_cluster = app["k8s_cluster_name"]
        containers = app["containers"]
        base = APP_BASELINES[app_id]

        app_rows.append(
            {
                "app_id": app_id,
                "display_name": app["display_name"],
                "infra_type": infra_type,
                "os_type": app["os_type"],
                "host_name": host_name,
                "k8s_cluster_name": k8s_cluster,
                "containers_csv": ",".join(containers),
                "sla_target_pct": float(app["sla_target_pct"]),
                "description": app["description"],
            }
        )

        # Smooth autocorrelated baselines
        cpu = (
            base["cpu"]
            + 16.0 * traffic_wave
            + _ar1_noise(rng, n_steps, phi=0.88, scale=2.2)
        )
        mem = (
            base["mem"]
            + 6.0 * traffic_wave
            + np.linspace(0.0, 4.5, n_steps)
            + _ar1_noise(rng, n_steps, phi=0.94, scale=1.0)
        )
        # Periodic sawtooth disk growth (log rotation / image cleanup every ~7 days)
        disk_cycle = ((np.arange(n_steps) + app_idx * 350) % (7 * steps_per_day)) / (7 * steps_per_day)
        disk = (
            base["disk"]
            + 14.0 * disk_cycle
            + _ar1_noise(rng, n_steps, phi=0.95, scale=0.45)
        )
        iowait = (
            base["iowait"]
            + 2.8 * traffic_wave
            + np.abs(_ar1_noise(rng, n_steps, phi=0.82, scale=0.8))
        )
        load_1m = (
            base["load"]
            + 1.3 * traffic_wave
            + np.abs(_ar1_noise(rng, n_steps, phi=0.85, scale=0.25))
        )
        net_err = np.clip(
            base["net_err"] + np.abs(_ar1_noise(rng, n_steps, phi=0.70, scale=0.04)),
            0.0,
            100.0,
        )
        latency = (
            base["latency"]
            + 55.0 * traffic_wave
            + np.abs(_ar1_noise(rng, n_steps, phi=0.85, scale=12.0))
        )
        http_err = np.clip(
            base["http_err"] + np.abs(_ar1_noise(rng, n_steps, phi=0.75, scale=0.09)),
            0.0,
            100.0,
        )
        queue = np.clip(
            base["queue"]
            + 5.0 * traffic_wave
            + _ar1_noise(rng, n_steps, phi=0.82, scale=1.1),
            0.0,
            500.0,
        )
        active_containers = np.round(
            np.clip(
                base["containers"] + 3.0 * traffic_wave + _ar1_noise(rng, n_steps, phi=0.80, scale=0.8),
                1.0,
                500.0,
            )
        )
        restarts = rng.poisson(0.03, size=n_steps).astype(float)
        if infra_type == "timer_vm":
            timer_failures = rng.poisson(0.05, size=n_steps).astype(float)
        else:
            timer_failures = np.full(n_steps, np.nan, dtype=float)

        is_outage = np.zeros(n_steps, dtype=int)
        step_phase = np.array(["baseline"] * n_steps, dtype=object)
        step_archetype: list[str | None] = [None] * n_steps

        # Inject transient false-alarm blips (self-recovering, no outage)
        blip_anchors = [int(round((220 + k * 1050 + app_idx * 170) * scale)) for k in range(7)]
        for b_idx in blip_anchors:
            if 10 <= b_idx < n_steps - 20:
                blip_len = int(rng.integers(2, 4))  # 10-15 min isolated spike
                if rng.random() < 0.5:
                    cpu[b_idx : b_idx + blip_len] += rng.uniform(22.0, 32.0)
                else:
                    latency[b_idx : b_idx + blip_len] += rng.uniform(180.0, 300.0)
                for j in range(b_idx, b_idx + blip_len):
                    step_phase[j] = "blip"

        # Inject true incidents with multi-signal precursors
        archetypes = INFRA_ARCHETYPES[infra_type]
        for inc_i, base_c in enumerate(base_centers):
            jitter = int(rng.integers(-65, 66))
            start_idx = int(np.clip(base_c + jitter, 60, n_steps - 30))
            precursor_len = int(rng.integers(12, 22))  # 60-110 min precursor ramp
            outage_len = int(rng.integers(4, 8))      # 20-35 min active outage
            recovery_len = int(rng.integers(4, 7))    # 20-30 min recovery

            pre_start = max(0, start_idx - precursor_len)
            out_end = min(n_steps, start_idx + outage_len)
            rec_end = min(n_steps, out_end + recovery_len)

            archetype = archetypes[(inc_i + app_idx) % len(archetypes)]

            # Precursor ramp curve [0 -> 1]
            ramp_len = start_idx - pre_start
            ramp = np.linspace(0.08, 1.0, ramp_len) ** 1.4
            rec_len_actual = rec_end - out_end
            rec_curve = np.linspace(0.75, 0.0, rec_len_actual) if rec_len_actual > 0 else np.array([])

            def _apply_curve(arr: np.ndarray, peak: float, out_peak: float | None = None) -> None:
                op = peak * 1.25 if out_peak is None else out_peak
                arr[pre_start:start_idx] += peak * ramp
                arr[start_idx:out_end] += op + rng.uniform(-0.05 * op, 0.08 * op, size=out_end - start_idx)
                if rec_len_actual > 0:
                    arr[out_end:rec_end] += peak * 0.65 * rec_curve

            if archetype == "memory_leak_oom":
                _apply_curve(mem, peak=36.0, out_peak=44.0)
                _apply_curve(cpu, peak=18.0, out_peak=28.0)
                _apply_curve(latency, peak=520.0, out_peak=1350.0)
                _apply_curve(http_err, peak=1.6, out_peak=9.5)
                restarts[start_idx - 2 : out_end] += rng.integers(1, 5, size=out_end - (start_idx - 2))
            elif archetype == "disk_saturation_iowait":
                _apply_curve(disk, peak=32.0, out_peak=40.0)
                _apply_curve(iowait, peak=26.0, out_peak=42.0)
                _apply_curve(load_1m, peak=3.8, out_peak=7.5)
                _apply_curve(latency, peak=450.0, out_peak=1200.0)
                _apply_curve(http_err, peak=1.4, out_peak=8.2)
            elif archetype == "build_queue_cascade":
                _apply_curve(queue, peak=24.0, out_peak=42.0)
                _apply_curve(cpu, peak=38.0, out_peak=52.0)
                _apply_curve(mem, peak=18.0, out_peak=26.0)
                _apply_curve(latency, peak=640.0, out_peak=1650.0)
                _apply_curve(http_err, peak=2.0, out_peak=11.0)
                _apply_curve(net_err, peak=1.2, out_peak=4.5)
            elif archetype == "systemd_timer_pileup":
                tf_ramp = np.round(3.5 * ramp)
                timer_failures[pre_start:start_idx] += tf_ramp
                timer_failures[start_idx:out_end] += rng.integers(4, 9, size=out_end - start_idx)
                _apply_curve(load_1m, peak=5.2, out_peak=9.8)
                _apply_curve(cpu, peak=32.0, out_peak=48.0)
                active_containers[pre_start:out_end] += np.round(np.linspace(2, 16, out_end - pre_start))
                _apply_curve(latency, peak=480.0, out_peak=1250.0)
                _apply_curve(http_err, peak=1.5, out_peak=8.5)
            else:  # k8s_crashloop_eviction
                restarts[pre_start + ramp_len // 2 : start_idx] += rng.integers(1, 3, size=start_idx - (pre_start + ramp_len // 2))
                restarts[start_idx:out_end] += rng.integers(3, 8, size=out_end - start_idx)
                _apply_curve(mem, peak=28.0, out_peak=38.0)
                _apply_curve(cpu, peak=26.0, out_peak=36.0)
                _apply_curve(latency, peak=580.0, out_peak=1450.0)
                _apply_curve(http_err, peak=2.2, out_peak=12.0)
                _apply_curve(net_err, peak=1.5, out_peak=5.0)

            is_outage[start_idx:out_end] = 1
            for j in range(pre_start, start_idx):
                if step_phase[j] != "outage":
                    step_phase[j] = "precursor"
                    step_archetype[j] = archetype
            for j in range(start_idx, out_end):
                step_phase[j] = "outage"
                step_archetype[j] = archetype

            incident_rows.append(
                {
                    "incident_id": f"INC-{incident_counter:04d}",
                    "app_id": app_id,
                    "infra_type": infra_type,
                    "root_cause": archetype,
                    "severity": "SEV1" if outage_len >= 6 else "SEV2",
                    "start_time": timestamps[start_idx],
                    "end_time": timestamps[out_end - 1],
                    "duration_minutes": int((out_end - start_idx) * freq_minutes),
                    "precursor_minutes": int(ramp_len * freq_minutes),
                }
            )
            incident_counter += 1

        # Clip physical bounds before computing ground-truth health score
        cpu_c = np.clip(cpu, 2.0, 99.8)
        mem_c = np.clip(mem, 8.0, 99.5)
        disk_c = np.clip(disk, 10.0, 99.5)
        iowait_c = np.clip(iowait, 0.2, 85.0)
        load_c = np.clip(load_1m, 0.1, 32.0)
        net_err_c = np.clip(net_err, 0.0, 40.0)
        latency_c = np.clip(latency, 18.0, 12000.0)
        http_err_c = np.clip(http_err, 0.0, 65.0)
        queue_c = np.round(np.clip(queue, 0.0, 250.0))
        restarts_c = np.round(np.clip(restarts, 0.0, 50.0))
        active_c = np.round(np.clip(active_containers, 1.0, 250.0))
        if infra_type == "timer_vm":
            timer_c = np.round(np.clip(timer_failures, 0.0, 50.0))
        else:
            timer_c = timer_failures

        health_score = compute_health_score(
            cpu=cpu_c,
            mem=mem_c,
            disk=disk_c,
            iowait=iowait_c,
            latency_ms=latency_c,
            http_err_pct=http_err_c,
            restarts=restarts_c,
            timer_failures=timer_c,
            queue_depth=queue_c,
        )
        # Ensure active outage timestamps consistently register < 40 health
        health_score = np.where(is_outage == 1, np.minimum(health_score, 34.0), health_score)
        health_status = np.where(
            health_score < 40.0,
            "OUTAGE",
            np.where(health_score < 75.0, "DEGRADED", "HEALTHY"),
        )

        # Inject realistic OTel scrape dropouts (~1.5% random NaNs)
        for arr in (cpu_c, latency_c, iowait_c):
            drop_mask = rng.random(n_steps) < 0.015
            arr[drop_mask] = np.nan

        # Inject ~0.12% corrupt out-of-range telemetry values (caught by cleaning audit)
        n_corrupt_cpu = max(4, int(round(0.0012 * n_steps)))
        corrupt_cpu_idx = rng.choice(n_steps, size=n_corrupt_cpu, replace=False)
        cpu_c[corrupt_cpu_idx] = rng.uniform(112.0, 158.0, size=n_corrupt_cpu)

        n_corrupt_lat = max(4, int(round(0.0012 * n_steps)))
        corrupt_lat_idx = rng.choice(n_steps, size=n_corrupt_lat, replace=False)
        latency_c[corrupt_lat_idx] = rng.uniform(-55.0, -4.0, size=n_corrupt_lat)

        n_corrupt_mem = max(3, int(round(0.0008 * n_steps)))
        corrupt_mem_idx = rng.choice(n_steps, size=n_corrupt_mem, replace=False)
        mem_c[corrupt_mem_idx] = rng.uniform(106.0, 132.0, size=n_corrupt_mem)

        df_app = pd.DataFrame(
            {
                "timestamp": timestamps,
                "app_id": app_id,
                "infra_type": infra_type,
                "os_type": app["os_type"],
                "host_name": host_name,
                "k8s_cluster_name": k8s_cluster,
                "system_cpu_utilization": np.round(cpu_c, 2),
                "system_memory_utilization": np.round(mem_c, 2),
                "system_disk_utilization": np.round(disk_c, 2),
                "system_disk_iowait_pct": np.round(iowait_c, 2),
                "system_load_1m": np.round(load_c, 2),
                "system_network_error_rate": np.round(net_err_c, 3),
                "container_restart_count": restarts_c,
                "systemd_timer_failures": timer_c,
                "http_request_latency_p95_ms": np.round(latency_c, 1),
                "http_error_rate_pct": np.round(http_err_c, 3),
                "vm_build_queue_depth": queue_c,
                "active_containers": active_c,
                "health_score": np.round(health_score, 2),
                "health_status": health_status,
                "is_outage": is_outage,
            }
        )
        metric_frames.append(df_app)

        # Generate correlated OTel logs per 5-min bucket
        for i in range(n_steps):
            phase = str(step_phase[i])
            archetype = step_archetype[i]
            if phase == "baseline":
                n_logs = 1 if rng.random() < 0.72 else 2
            elif phase == "blip":
                n_logs = int(rng.integers(2, 4))
            elif phase == "precursor":
                n_logs = int(rng.integers(3, 6))
            else:
                n_logs = int(rng.integers(5, 9))

            base_ts = timestamps[i]
            for l_i in range(n_logs):
                sev, ev_type, body = _make_log_message(
                    archetype=archetype,
                    phase=phase,
                    app_id=app_id,
                    container=containers[int(rng.integers(0, len(containers)))],
                    rng=rng,
                )
                # During precursor, mix INFO and WARN/ERROR
                if phase == "precursor" and l_i == 0 and rng.random() < 0.35:
                    sev, ev_type, body = _make_log_message(None, "baseline", app_id, containers[0], rng)
                log_ts = base_ts + pd.Timedelta(seconds=int(rng.integers(0, freq_minutes * 60)))
                container_name = containers[int(rng.integers(0, len(containers)))]
                log_records.append(
                    {
                        "timestamp": log_ts,
                        "trace_id": _deterministic_id(f"trace-{app_id}-{i}-{l_i}"),
                        "span_id": _deterministic_id(f"span-{app_id}-{i}-{l_i}")[:8],
                        "app_id": app_id,
                        "infra_type": infra_type,
                        "host_name": host_name,
                        "container_name": container_name,
                        "k8s_pod_name": f"{container_name}-{app_idx}x{i % 97}" if k8s_cluster else None,
                        "log_iostream": "stderr" if sev in {"ERROR", "FATAL"} else "stdout",
                        "severity_text": sev,
                        "severity_number": LOG_SEVERITY_NUMBERS[sev],
                        "event_type": ev_type,
                        "body": body,
                    }
                )

    df_apps = pd.DataFrame(app_rows)
    df_metrics = pd.concat(metric_frames, ignore_index=True).sort_values(
        ["app_id", "timestamp"]
    ).reset_index(drop=True)
    df_logs = pd.DataFrame(log_records).sort_values(
        ["timestamp", "app_id"]
    ).reset_index(drop=True)
    df_incidents = pd.DataFrame(incident_rows).sort_values(
        ["start_time", "app_id"]
    ).reset_index(drop=True)

    paths = {
        "ontology_applications": out_dir / "ontology_applications.parquet",
        "otel_metrics": out_dir / "otel_metrics.parquet",
        "otel_logs": out_dir / "otel_logs.parquet",
        "incidents": out_dir / "incidents.parquet",
    }
    df_apps.to_parquet(paths["ontology_applications"], index=False)
    df_metrics.to_parquet(paths["otel_metrics"], index=False)
    df_logs.to_parquet(paths["otel_logs"], index=False)
    df_incidents.to_parquet(paths["incidents"], index=False)
    return paths
