"""Turning monitoring results into alerts, written to a JSON log and optionally a webhook."""
from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

log = logging.getLogger("monitor.alerts")


class AlertManager:
    def __init__(self, output: str, webhook_url: str = ""):
        self.output = Path(output)
        self.webhook_url = webhook_url
        self.alerts: list[dict] = []

    def raise_alert(self, month: str, severity: str, kind: str, message: str) -> None:
        alert = {"month": month, "severity": severity, "type": kind, "message": message}
        self.alerts.append(alert)
        log.warning("[%s] %s | %s: %s", severity.upper(), month, kind, message)
        if self.webhook_url:
            self._send(alert)

    def _send(self, alert: dict) -> None:
        body = json.dumps({"text": f"[{alert['severity'].upper()}] {alert['month']} {alert['type']}: {alert['message']}"})
        req = urllib.request.Request(self.webhook_url, data=body.encode(), headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception as exc:  # alerting must never crash the pipeline
            log.error("webhook failed: %s", exc)

    def save(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(self.alerts, indent=2))
