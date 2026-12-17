"""Run the full monitoring simulation.

A bike demand model is trained on January to March 2011 and then "deployed".
Each following month arrives as a production batch. For every batch the pipeline:

  1. validates the data and quarantines broken rows
  2. checks every feature for data drift against the training data
  3. scores the batch and, once the real demand is known, measures performance
  4. runs a Page Hinkley detector over the hourly errors to catch concept drift
  5. raises alerts and, when the rules say so, retrains a challenger model and
     promotes it in the MLflow model registry if it beats the current champion

The same months are also scored by a static model that is never retrained, so
the value of monitoring can be measured directly.

Usage:  python pipeline.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from monitor.alerts import AlertManager  # noqa: E402
from monitor.data import inject_sensor_fault, load_data, monthly_batches  # noqa: E402
from monitor.detectors import PageHinkley  # noqa: E402
from monitor.drift import feature_drift_report  # noqa: E402
from monitor.model import evaluate, log_run, predict, train_model  # noqa: E402
from monitor.report import build_report  # noqa: E402
from monitor.retrain import champion_vs_challenger  # noqa: E402
from monitor.validation import validate_batch  # noqa: E402

FAULT_MONTH = "Oct"  # month where a broken weather feed is simulated
MODEL_NAME = "bike-demand-forecaster"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pipeline")


def quarantine(batch: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, int]:
    """Drop rows that fail validation so the model only scores clean data."""
    bad = batch[cfg["data"]["numeric_features"]].isna().any(axis=1)
    for col, (lo, hi) in cfg["validation"]["ranges"].items():
        bad |= (batch[col] < lo) | (batch[col] > hi)
    return batch[~bad].reset_index(drop=True), int(bad.sum())


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    dcfg = cfg["data"]
    num, cat, target = dcfg["numeric_features"], dcfg["categorical_features"], dcfg["target"]
    features = num + cat

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("bike-demand-monitoring")
    client = MlflowClient()

    df = load_data(ROOT / dcfg["path"])
    batches = monthly_batches(df, dcfg["month_order"])
    init_months = dcfg["initial_training_months"]

    # ---- initial champion: train on Jan, Feb and most of March, hold out the end of March
    history = [batches[m] for m in init_months]
    last = history[-1]
    cut = int(len(last) * (1 - cfg["retraining"]["holdout_share"]))
    train0 = pd.concat(history[:-1] + [last.iloc[:cut]], ignore_index=True)
    hold0 = last.iloc[cut:]
    champion = train_model(train0, num, cat, target, cfg["model"])
    base_metrics = evaluate(hold0[target], predict(champion, hold0, num, cat))
    baseline_mae = base_metrics["mae"]
    static_model = champion  # never retrained, used as the "no monitoring" comparison
    run_id = log_run("champion_v1_initial", champion, cfg["model"],
                     {f"holdout_{k}": v for k, v in base_metrics.items()},
                     {"trained_on": "Jan to March 2011", "reason": "initial deployment"},
                     register_as=MODEL_NAME)
    first = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    client.set_registered_model_alias(MODEL_NAME, "champion", str(first))
    log.info("initial champion trained on %d rows, holdout MAE %.1f", len(train0), baseline_mae)

    reference = train0
    alerts = AlertManager(str(ROOT / cfg["alerts"]["output"]), cfg["alerts"]["webhook_url"])
    ph_cfg = cfg["page_hinkley"]

    summary, drift_rows, ph_traces = [], [], {}
    champion_version = 1

    for month in dcfg["month_order"]:
        if month in init_months:
            continue
        raw = batches[month]
        injected = month == FAULT_MONTH
        if injected:
            raw = inject_sensor_fault(raw)

        # 1. validation
        issues = validate_batch(raw, features, cfg["validation"])
        batch, dropped = quarantine(raw, cfg) if issues else (raw, 0)
        for issue in issues:
            alerts.raise_alert(month, "critical", f"data_quality:{issue['check']}",
                               f"{issue.get('column', '')} {issue['detail']}".strip())
        if dropped:
            alerts.raise_alert(month, "warning", "quarantine", f"{dropped} rows quarantined before scoring")

        # 2. data drift against the champion's training data
        drift = feature_drift_report(reference, batch, num, cat, cfg["drift"])
        drift.insert(0, "month", month)
        drift_rows.append(drift)
        drifted = drift.loc[drift.status == "drift", "feature"].tolist()
        data_drift = len(drifted) >= cfg["drift"]["min_features_drifted"]
        if data_drift:
            alerts.raise_alert(month, "warning", "data_drift", f"drift in {', '.join(drifted)}")

        # 3. performance once labels are known
        preds = predict(champion, batch, num, cat)
        metrics = evaluate(batch[target], preds)
        static_metrics = evaluate(batch[target], predict(static_model, batch, num, cat))
        degradation = metrics["mae"] / baseline_mae - 1
        perf_alert = degradation > cfg["performance"]["mae_degradation_alert"]
        if perf_alert:
            alerts.raise_alert(month, "critical", "performance",
                               f"MAE {metrics['mae']:.1f} is {degradation:.0%} worse than baseline {baseline_mae:.1f}")

        # 4. concept drift: Page Hinkley over hourly absolute errors
        ph = PageHinkley(**ph_cfg)
        errors = np.abs(batch[target].values - preds)
        trace, alarm_at = [], None
        for i, e in enumerate(errors):
            fired = ph.update(float(e))
            trace.append(ph.cumulative - ph.minimum)
            if fired and alarm_at is None:
                alarm_at = i
        ph_traces[month] = {"trace": trace, "alarm_at": alarm_at}
        if alarm_at is not None:
            alerts.raise_alert(month, "warning", "concept_drift",
                               f"Page Hinkley alarm after {alarm_at} hours of the month")

        # 5. retraining decision
        retrain_reason = None
        if perf_alert:
            retrain_reason = "performance degradation"
        elif data_drift and alarm_at is not None:
            retrain_reason = "data drift plus concept drift alarm"

        history.append(batch)
        promoted, challenger_mae = False, None
        if retrain_reason:
            result = champion_vs_challenger(champion, history, num, cat, target,
                                            cfg["model"], cfg["retraining"])
            challenger_mae = result["challenger_mae"]
            promoted = bool(result["promote"])
            if promoted:
                champion_version += 1
                champion = result["challenger"]
                reference = result["train_data"]
                baseline_mae = result["challenger_mae"]
                log_run(f"champion_v{champion_version}_{month}", champion, cfg["model"],
                        {"holdout_mae": result["challenger_mae"],
                         "previous_champion_holdout_mae": result["champion_mae"]},
                        {"trained_on": f"last {cfg['retraining']['window_months']} months up to {month}",
                         "reason": retrain_reason},
                        register_as=MODEL_NAME)
                latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
                client.set_registered_model_alias(MODEL_NAME, "champion", str(latest))
                alerts.raise_alert(month, "info", "retraining",
                                   f"challenger promoted to v{champion_version} "
                                   f"(holdout MAE {result['challenger_mae']:.1f} vs {result['champion_mae']:.1f})")
            else:
                alerts.raise_alert(month, "info", "retraining",
                                   f"challenger rejected (holdout MAE {result['challenger_mae']:.1f} "
                                   f"vs champion {result['champion_mae']:.1f})")

        summary.append({
            "month": month,
            "rows_scored": len(batch),
            "rows_quarantined": dropped,
            "fault_injected": injected,
            "validation_issues": len(issues),
            "features_drifted": len(drifted),
            "max_psi": float(drift.psi.max()),
            "mae_monitored": round(metrics["mae"], 2),
            "mae_static": round(static_metrics["mae"], 2),
            "r2_monitored": round(metrics["r2"], 3),
            "r2_static": round(static_metrics["r2"], 3),
            "degradation_vs_baseline": round(degradation, 3),
            "page_hinkley_alarm_hour": alarm_at,
            "retrain_reason": retrain_reason,
            "challenger_holdout_mae": None if challenger_mae is None else round(challenger_mae, 2),
            "promoted": promoted,
            "champion_version_after": champion_version,
        })

    alerts.save()
    out = ROOT / "reports"
    summary_df = pd.DataFrame(summary)
    drift_df = pd.concat(drift_rows, ignore_index=True)
    summary_df.to_csv(out / "monthly_summary.csv", index=False)
    drift_df.to_csv(out / "drift_by_month.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({
        "initial_training_rows": len(train0),
        "initial_holdout_mae": round(base_metrics["mae"], 2),
        "initial_holdout_r2": round(base_metrics["r2"], 3),
        "fault_month": FAULT_MONTH,
        "total_alerts": len(alerts.alerts),
        "model_versions": champion_version,
        "mean_mae_static": round(summary_df.mae_static.mean(), 2),
        "mean_mae_monitored": round(summary_df.mae_monitored.mean(), 2),
    }, indent=2))
    build_report(summary_df, drift_df, ph_traces, batches, train0, alerts.alerts, out,
                 ph_threshold=ph_cfg["threshold"])
    log.info("done: %d alerts, %d model versions", len(alerts.alerts), champion_version)


if __name__ == "__main__":
    main()
