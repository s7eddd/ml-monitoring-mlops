"""Data drift metrics: PSI, Kolmogorov Smirnov, Jensen Shannon and chi square."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

EPS = 1e-4  # smoothing so empty bins do not make PSI explode


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using quantile bins taken from the reference data."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = ref_share + EPS, cur_share + EPS
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.dropna()) | set(current.dropna()), key=str)
    ref = reference.value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    cur = current.value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def js_distance(reference: np.ndarray, current: np.ndarray, bins: int = 20) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    lo, hi = min(reference.min(), current.min()), max(reference.max(), current.max())
    edges = np.linspace(lo, hi, bins + 1)
    p = np.histogram(reference, edges)[0] + EPS
    q = np.histogram(current, edges)[0] + EPS
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2))


@dataclass
class FeatureDrift:
    feature: str
    kind: str
    psi: float
    test: str
    p_value: float
    js: float | None
    status: str  # ok, warning, drift


def feature_drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                         numeric: list[str], categorical: list[str], cfg: dict) -> pd.DataFrame:
    rows: list[FeatureDrift] = []
    for col in numeric:
        ref, cur = reference[col].dropna().values, current[col].dropna().values
        p = psi(ref, cur, cfg["psi_bins"])
        ks_p = float(stats.ks_2samp(ref, cur).pvalue)
        js = js_distance(ref, cur)
        drifted = p >= cfg["psi_alert"] or (ks_p < cfg["ks_pvalue"] and js >= cfg["js_alert"])
        status = "drift" if drifted else ("warning" if p >= cfg["psi_warning"] else "ok")
        rows.append(FeatureDrift(col, "numeric", round(p, 4), "ks", ks_p, round(js, 4), status))
    for col in categorical:
        p = categorical_psi(reference[col], current[col])
        cats = sorted(set(reference[col].dropna()) | set(current[col].dropna()), key=str)
        table = np.vstack([
            reference[col].value_counts().reindex(cats, fill_value=0).values,
            current[col].value_counts().reindex(cats, fill_value=0).values,
        ]) + 1  # add one so rare categories do not break the test
        chi_p = float(stats.chi2_contingency(table)[1])
        drifted = p >= cfg["psi_alert"]
        status = "drift" if drifted else ("warning" if p >= cfg["psi_warning"] else "ok")
        rows.append(FeatureDrift(col, "categorical", round(p, 4), "chi2", chi_p, None, status))
    return pd.DataFrame([asdict(r) for r in rows])
