"""Training utilities: metrics, sequences, LSTM, backtest protocol."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting import Forecaster
from src.lstm_model import DemandLSTM
from src.train import _build_sequences, backtest, backtest_metrics, evaluate, holdout_origins


def test_evaluate_known_values():
    m = evaluate(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert m["mape"] == pytest.approx(0.10)
    assert m["wape"] == pytest.approx(30 / 300)
    assert m["bias"] == pytest.approx(-5.0)


def test_evaluate_ignores_zero_actuals_in_mape():
    assert evaluate(np.array([0.0, 100.0]), np.array([50.0, 110.0]))["mape"] == pytest.approx(0.10)


def test_holdout_origins_are_weekly_and_cover_holdout():
    raw = pd.DataFrame({"date": pd.date_range("2023-01-01", "2023-12-31")})
    origins = holdout_origins(raw, 4)
    assert len(origins) == 4
    assert origins[-1] + pd.Timedelta(days=6) == pd.Timestamp("2023-12-31")
    assert all((b - a).days == 7 for a, b in zip(origins, origins[1:]))


class _Naive(Forecaster):
    """Seasonal naive: demand 7 days earlier. Must only see data before the origin."""

    def predict(self, history, origin, horizon, planned=None):
        h = history[history["date"] < origin]
        rows = []
        for (sku, store), g in h.groupby(["sku_id", "store_id"]):
            last = g.sort_values("date")["demand"].to_numpy()[-7:]
            for i in range(horizon):
                rows.append({"sku_id": sku, "store_id": store, "date": origin + pd.Timedelta(days=i),
                             "step": i + 1, "yhat": float(last[i % 7])})
        return pd.DataFrame(rows)


def test_backtest_protocol(raw_df):
    origins = holdout_origins(raw_df, 3)
    res = backtest(lambda o: _Naive(), raw_df, origins)
    n_series = raw_df.groupby(["sku_id", "store_id"]).ngroups
    assert len(res) == n_series * 7 * 3
    assert set(res["origin"]) == set(origins)
    m = backtest_metrics(res)
    assert {"mape", "wape", "mape_h1", "mape_h7", "mape_S01"} <= set(m)


def test_build_sequences_shape():
    df = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=80), "sku_id": "A",
                       "store_id": "S01", "demand": np.arange(80.0)})
    X, y = _build_sequences(df, seq_len=28, horizon=7)
    assert X.shape == (46, 28) and y.shape == (46, 7)


def test_lstm_forward_shape():
    import torch

    out = DemandLSTM(hidden_size=16)(torch.randn(4, 28, 1))
    assert out.shape == (4, 7) and not torch.isnan(out).any()
