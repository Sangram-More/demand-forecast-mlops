"""Unit tests for the training pipeline in src/train.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.train import DemandLSTM, _build_sequences, evaluate


# ── evaluate() ────────────────────────────────────────────────────────────────

def test_evaluate_perfect_prediction():
    y = np.array([100.0, 200.0, 300.0])
    m = evaluate(y, y)
    assert m["mape"] == pytest.approx(0.0, abs=1e-9)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["mae"] == pytest.approx(0.0, abs=1e-9)
    assert m["bias"] == pytest.approx(0.0, abs=1e-9)


def test_evaluate_known_mape():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    m = evaluate(y_true, y_pred)
    expected_mape = (10.0 / 100.0 + 20.0 / 200.0) / 2  # = 0.10
    assert m["mape"] == pytest.approx(expected_mape, rel=1e-6)


def test_evaluate_ignores_zero_true_values():
    y_true = np.array([0.0, 100.0])
    y_pred = np.array([50.0, 110.0])
    m = evaluate(y_true, y_pred)
    # Only the second pair contributes to MAPE
    assert m["mape"] == pytest.approx(0.10, rel=1e-6)


def test_evaluate_positive_bias_when_over_forecast():
    y_true = np.array([100.0])
    y_pred = np.array([120.0])
    m = evaluate(y_true, y_pred)
    assert m["bias"] > 0


# ── _build_sequences() ────────────────────────────────────────────────────────

def _make_series(n_days: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "sku_id": "SKU_001",
            "store_id": "S01",
            "demand": rng.integers(50, 200, size=n_days).astype(float),
        }
    )


def test_build_sequences_shape():
    df = _make_series(80)
    X, y = _build_sequences(df, seq_len=28, horizon=7)
    # Expected windows: 80 - 28 - 7 + 1 = 46
    assert X.shape == (46, 28)
    assert y.shape == (46, 7)


def test_build_sequences_log1p_scaling():
    df = _make_series(60)
    X, _ = _build_sequences(df, seq_len=28, horizon=7)
    # All values should be >= 0 (log1p of non-negative demand)
    assert (X >= 0).all()


def test_build_sequences_skips_short_groups():
    short_df = _make_series(30)  # 30 < 28+7=35
    X, y = _build_sequences(short_df, seq_len=28, horizon=7)
    assert len(X) == 0


# ── DemandLSTM ────────────────────────────────────────────────────────────────

def test_lstm_forward_shape():
    import torch
    model = DemandLSTM(input_size=1, hidden_size=16, num_layers=2, output_size=7)
    x = torch.randn(4, 28, 1)  # batch=4, seq=28, features=1
    out = model(x)
    assert out.shape == (4, 7)


def test_lstm_output_no_nan():
    import torch
    model = DemandLSTM()
    x = torch.randn(2, 28, 1)
    out = model(x)
    assert not torch.isnan(out).any()
