"""Charts and a self contained HTML monitoring report."""
from __future__ import annotations

import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAVY, RED, GREY, GREEN, AMBER = "#1f3a5f", "#c0392b", "#9aa5b1", "#2e7d32", "#e69f00"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "font.family": "DejaVu Sans"})


def _performance_chart(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(summary))
    ax.plot(x, summary.mae_static, "o-", color=GREY, lw=2, label="Static model (never retrained)")
    ax.plot(x, summary.mae_monitored, "o-", color=NAVY, lw=2.4, label="Monitored model (retrained on alerts)")
    for i, row in summary.iterrows():
        if row.promoted:
            ax.axvline(i, color=GREEN, ls=":", lw=1.2)
            ax.annotate("retrained", (i, row.mae_monitored),
                        textcoords="offset points", xytext=(4, 10), color=GREEN, fontsize=8)
        if row.fault_injected:
            ax.annotate("sensor fault injected,\nbad rows quarantined", (i, row.mae_monitored),
                        textcoords="offset points", xytext=(-48, -30), color=RED, fontsize=8)
    ax.set_ylim(15, max(summary.mae_static.max(), summary.mae_monitored.max()) * 1.12)
    ax.set_xticks(x, summary.month)
    ax.set_ylabel("Mean absolute error (bikes per hour)")
    ax.set_title("Monthly error in production: static vs monitored model", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _psi_heatmap(drift: pd.DataFrame, path: Path) -> None:
    pivot = drift.pivot(index="feature", columns="month", values="psi")
    pivot = pivot[drift.month.unique()]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    vmax = max(0.5, float(pivot.values.max()))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 * vmax else "black")
    ax.set_title("Population Stability Index by feature and month (0.25 or more = drift)",
                 loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _distribution_chart(reference: pd.DataFrame, batches: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bins = np.linspace(0, 1, 30)
    ax.hist(reference.temp, bins=bins, alpha=0.55, color=NAVY, density=True, label="Training data (Jan to Mar)")
    ax.hist(batches["July"].temp, bins=bins, alpha=0.55, color=AMBER, density=True, label="Production: July")
    ax.set_xlabel("Normalised temperature")
    ax.set_ylabel("Density")
    ax.set_title("Why the model drifts: summer temperatures were never seen in training",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _page_hinkley_chart(ph_traces: dict, path: Path, threshold: float) -> None:
    month = next((m for m, t in ph_traces.items() if t["alarm_at"] is not None), list(ph_traces)[0])
    trace = ph_traces[month]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(trace["trace"], color=NAVY, lw=1.4, label="Page Hinkley statistic")
    ax.axhline(threshold, color=RED, ls="--", lw=1.2, label="Alarm threshold")
    if trace["alarm_at"] is not None:
        ax.axvline(trace["alarm_at"], color=RED, lw=1, alpha=0.6)
        ax.annotate(f"alarm after {trace['alarm_at']} hours", (trace["alarm_at"], threshold),
                    textcoords="offset points", xytext=(6, 8), color=RED, fontsize=8)
    ax.set_xlabel(f"Hour of the month ({month})")
    ax.set_title(f"Streaming concept drift detection on hourly errors, {month}", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _img(path: Path) -> str:
    return f'<div class="chart">{path.read_text(encoding="utf-8").split("?>", 1)[-1]}</div>'


def build_report(summary, drift, ph_traces, batches, reference, alerts, out: Path,
                 ph_threshold: float = 2500.0) -> None:
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    charts = {
        "performance": fig_dir / "01_performance_static_vs_monitored.svg",
        "psi": fig_dir / "02_psi_heatmap.svg",
        "dist": fig_dir / "03_temperature_drift.svg",
        "ph": fig_dir / "04_page_hinkley.svg",
    }
    _performance_chart(summary, charts["performance"])
    _psi_heatmap(drift, charts["psi"])
    _distribution_chart(reference, batches, charts["dist"])
    _page_hinkley_chart(ph_traces, charts["ph"], threshold=ph_threshold)

    sev_colour = {"critical": RED, "warning": AMBER, "info": GREEN}
    alert_rows = "".join(
        f"<tr><td>{html.escape(a['month'])}</td>"
        f"<td style='color:{sev_colour.get(a['severity'], NAVY)};font-weight:600'>{a['severity']}</td>"
        f"<td>{html.escape(a['type'])}</td><td>{html.escape(a['message'])}</td></tr>"
        for a in alerts)
    cols = ["month", "rows_scored", "rows_quarantined", "features_drifted", "max_psi",
            "mae_static", "mae_monitored", "page_hinkley_alarm_hour", "retrain_reason", "promoted"]
    table = summary[cols].to_html(index=False, na_rep="", float_format=lambda v: f"{v:.2f}", border=0)

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Model Monitoring Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:32px auto;color:#1c2833;padding:0 16px}}
h1{{color:{NAVY};margin-bottom:4px}} h2{{color:{NAVY};border-bottom:2px solid #e5e8ec;padding-bottom:4px;margin-top:36px}}
.kpis{{display:flex;gap:14px;flex-wrap:wrap}} .kpi{{background:#f4f6f9;border-radius:8px;padding:12px 16px;min-width:150px}}
.kpi b{{display:block;font-size:22px;color:{NAVY}}} .chart svg{{width:100%;height:auto;margin:10px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:6px 8px;border-bottom:1px solid #e5e8ec;text-align:left}}
th{{background:#f4f6f9}} .note{{color:#5d6d7e;font-size:13px}}
</style></head><body>
<h1>Bike demand model: production monitoring report</h1>
<p class="note">April to December 2011, one batch per month. October includes a deliberately injected sensor fault to test the validation layer.</p>
<div class="kpis">
<div class="kpi"><b>{summary.mae_static.mean():.1f}</b>avg MAE, static model</div>
<div class="kpi"><b>{summary.mae_monitored.mean():.1f}</b>avg MAE, monitored model</div>
<div class="kpi"><b>{int(summary.promoted.sum())}</b>models promoted</div>
<div class="kpi"><b>{len(alerts)}</b>alerts raised</div>
</div>
<h2>Performance</h2>{_img(charts['performance'])}
<h2>Data drift</h2>{_img(charts['psi'])}{_img(charts['dist'])}
<h2>Concept drift</h2>{_img(charts['ph'])}
<h2>Monthly summary</h2>{table}
<h2>Alert log</h2><table><tr><th>Month</th><th>Severity</th><th>Type</th><th>Message</th></tr>{alert_rows}</table>
</body></html>"""
    (out / "monitoring_report.html").write_text(page, encoding="utf-8")
