"""Loading the bike sharing data and splitting it into monthly production batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_data(path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for how to get the dataset.")
    df = pd.read_csv(path)
    df["hr"] = df["hr"].astype(int)
    return df


def monthly_batches(df: pd.DataFrame, month_order: list[str]) -> dict[str, pd.DataFrame]:
    """Return one DataFrame per month, in calendar order."""
    return {m: df[df["mnth"] == m].reset_index(drop=True) for m in month_order if (df["mnth"] == m).any()}


def inject_sensor_fault(batch: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Simulate a broken weather feed: humidity goes missing for part of the month
    and temperature arrives in Celsius instead of the normalised 0..1 scale.

    This is a deliberate, clearly labelled test of the validation layer. It is
    only applied to one month in the demo and is reported as injected.
    """
    rng = np.random.default_rng(seed)
    faulty = batch.copy()
    missing_idx = rng.choice(len(faulty), size=int(0.15 * len(faulty)), replace=False)
    faulty.loc[missing_idx, "hum"] = np.nan
    broken_idx = rng.choice(len(faulty), size=int(0.10 * len(faulty)), replace=False)
    # the dataset normalises temperature by dividing Celsius by 41
    faulty.loc[broken_idx, "temp"] = faulty.loc[broken_idx, "temp"] * 41
    return faulty
