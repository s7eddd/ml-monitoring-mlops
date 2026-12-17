"""Data validation: checks every batch before the model is allowed to score it."""
from __future__ import annotations

import pandas as pd


def validate_batch(batch: pd.DataFrame, features: list[str], cfg: dict) -> list[dict]:
    """Return a list of failed checks. An empty list means the batch is clean."""
    issues: list[dict] = []

    missing_cols = [c for c in features if c not in batch.columns]
    if missing_cols:
        issues.append({"check": "schema", "detail": f"missing columns: {missing_cols}"})
        return issues

    for col in features:
        share = float(batch[col].isna().mean())
        if share > cfg["max_missing_share"]:
            issues.append({"check": "missing_values", "column": col, "detail": f"{share:.1%} missing"})

    for col, (lo, hi) in cfg["ranges"].items():
        values = batch[col].dropna()
        bad = int(((values < lo) | (values > hi)).sum())
        if bad:
            issues.append({"check": "out_of_range", "column": col,
                           "detail": f"{bad} rows outside [{lo}, {hi}] (max seen {values.max():.2f})"})

    for col, allowed in cfg.get("allowed_categories", {}).items():
        unknown = sorted(set(batch[col].dropna()) - set(allowed))
        if unknown:
            issues.append({"check": "unknown_category", "column": col, "detail": f"unexpected values {unknown}"})

    return issues
