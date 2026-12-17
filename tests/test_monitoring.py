import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from monitor.detectors import PageHinkley  # noqa: E402
from monitor.drift import categorical_psi, js_distance, psi  # noqa: E402
from monitor.validation import validate_batch  # noqa: E402

rng = np.random.default_rng(0)

VALIDATION_CFG = {
    "ranges": {"temp": [0.0, 1.0]},
    "max_missing_share": 0.02,
    "allowed_categories": {"weathersit": ["clear", "cloudy/misty"]},
}


def test_psi_is_near_zero_for_same_distribution():
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    assert psi(a, b) < 0.02


def test_psi_flags_a_shifted_distribution():
    a = rng.normal(0, 1, 5000)
    b = rng.normal(1.5, 1, 5000)
    assert psi(a, b) > 0.25


def test_js_distance_is_bounded():
    a = rng.uniform(0, 1, 2000)
    b = rng.uniform(5, 6, 2000)
    assert 0.9 < js_distance(a, b) <= 1.0
    assert js_distance(a, a) == pytest.approx(0.0, abs=1e-6)


def test_categorical_psi_detects_new_mix():
    ref = pd.Series(["clear"] * 90 + ["rain"] * 10)
    cur = pd.Series(["clear"] * 40 + ["rain"] * 60)
    assert categorical_psi(ref, cur) > 0.25


def test_page_hinkley_stays_quiet_on_stable_errors():
    ph = PageHinkley(delta=5, threshold=500, min_samples=30)
    assert not any(ph.update(v) for v in rng.normal(20, 3, 500))


def test_page_hinkley_fires_when_errors_jump():
    ph = PageHinkley(delta=5, threshold=500, min_samples=30)
    stream = np.concatenate([rng.normal(20, 3, 300), rng.normal(80, 3, 300)])
    fired = [i for i, v in enumerate(stream) if ph.update(v)]
    assert fired and 300 <= fired[0] < 330


def test_validation_passes_clean_batch():
    batch = pd.DataFrame({"temp": [0.2, 0.5], "weathersit": ["clear", "cloudy/misty"]})
    assert validate_batch(batch, ["temp", "weathersit"], VALIDATION_CFG) == []


def test_validation_catches_bad_data():
    batch = pd.DataFrame({"temp": [0.2, 25.0, np.nan], "weathersit": ["clear", "fog", "clear"]})
    checks = {i["check"] for i in validate_batch(batch, ["temp", "weathersit"], VALIDATION_CFG)}
    assert {"missing_values", "out_of_range", "unknown_category"} <= checks


def test_validation_reports_missing_columns():
    batch = pd.DataFrame({"temp": [0.2]})
    issues = validate_batch(batch, ["temp", "weathersit"], VALIDATION_CFG)
    assert issues[0]["check"] == "schema"
