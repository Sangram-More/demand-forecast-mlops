"""Train Prophet, XGBoost, and LSTM demand forecasting models and register the champion in MLflow."""

# Ensure project root is on sys.path so `src.*` imports work when the file
# is executed directly (python src/train.py) as well as as a module (-m src.train).
import sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import io
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import mlflow.pytorch
import mlflow.xgboost

# Suppress advisory-only MLflow serialization warnings that clutter training output
logging.getLogger("mlflow.pyfunc").setLevel(logging.ERROR)
logging.getLogger("mlflow.pytorch").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from torch.utils.data import DataLoader, TensorDataset

from src.features import FEATURE_COLS, FeatureStore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STORES = ["S01", "S02", "S03"]
RAW_DIR = Path("data/raw")
FEATURES_DIR = Path("data/features")

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "demand-forecast")
REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
HOLDOUT_WEEKS = 8
SEQ_LEN = 28
HORIZON = 7


# ---------------------------------------------------------------------------
# Data loading and splitting
# ---------------------------------------------------------------------------

def load_and_split(holdout_weeks: int = HOLDOUT_WEEKS) -> tuple:
    """Load all stores, apply feature engineering, return four DataFrames.

    Returns: (raw_train, raw_holdout, feat_train, feat_holdout)
      raw_*  : raw demand columns — used by Prophet and LSTM
      feat_* : feature-engineered columns — used by XGBoost
    Also saves a reference distribution parquet for the drift detector.
    """
    raw_frames = []
    for store_id in STORES:
        df = pd.read_parquet(RAW_DIR / f"store_{store_id}.parquet")
        df["date"] = pd.to_datetime(df["date"])
        raw_frames.append(df)
    raw = pd.concat(raw_frames, ignore_index=True)

    max_date = raw["date"].max()
    holdout_start = max_date - pd.Timedelta(weeks=holdout_weeks) + pd.Timedelta(days=1)

    raw_train = raw[raw["date"] < holdout_start].copy()
    raw_holdout = raw[raw["date"] >= holdout_start].copy()

    # Feature engineering (fit on full dataset so encoders see all entities)
    fs = FeatureStore()
    full_featured = fs.fit_transform(raw)
    feat_train = full_featured[full_featured["date"] < holdout_start].copy()
    feat_holdout = full_featured[full_featured["date"] >= holdout_start].copy()

    # Save training feature distribution for drift detector (step 7.3)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    n_sample = min(5000, len(feat_train))
    feat_train[FEATURE_COLS].sample(n_sample, random_state=42).to_parquet(
        FEATURES_DIR / "reference_distribution.parquet"
    )

    print(f"Train  : {len(raw_train):>7,} rows  up to {holdout_start.date() - pd.Timedelta(days=1)}")
    print(f"Holdout: {len(raw_holdout):>7,} rows  from {holdout_start.date()}")
    return raw_train, raw_holdout, feat_train, feat_holdout


# ---------------------------------------------------------------------------
# Shared metrics
# ---------------------------------------------------------------------------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return mape, rmse, mae, bias (all floats)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    bias = float(np.mean(y_pred - y_true))
    return {"mape": mape, "rmse": rmse, "mae": mae, "bias": bias}


# ---------------------------------------------------------------------------
# Prophet
# ---------------------------------------------------------------------------

def train_prophet(raw_train: pd.DataFrame, raw_holdout: pd.DataFrame) -> tuple:
    """Train one Prophet model per SKU+store (60 total). Return (models_dict, metrics)."""
    from prophet import Prophet  # local import — slow to import, keep out of module scope

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    models: dict[tuple, object] = {}
    y_trues: list[float] = []
    y_preds: list[float] = []

    groups = list(raw_train.groupby(["sku_id", "store_id"]))
    total = len(groups)

    for idx, ((sku_id, store_id), grp) in enumerate(groups, 1):
        if idx == 1 or idx % 10 == 0:
            print(f"  Prophet [{idx:2d}/{total}] fitting ({sku_id}, {store_id}) ...")

        prophet_df = (
            grp[["date", "demand"]]
            .rename(columns={"date": "ds", "demand": "y"})
            .sort_values("ds")
        )
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
        )
        # Suppress Stan stdout / stderr
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            m.fit(prophet_df)

        holdout_grp = (
            raw_holdout[
                (raw_holdout["sku_id"] == sku_id) & (raw_holdout["store_id"] == store_id)
            ]
            .sort_values("date")
        )
        if holdout_grp.empty:
            continue

        future = m.make_future_dataframe(periods=len(holdout_grp))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            forecast = m.predict(future)

        pred_by_date = forecast.set_index("ds")["yhat"]
        preds = [
            pred_by_date.get(pd.Timestamp(d), np.nan)
            for d in holdout_grp["date"]
        ]

        y_trues.extend(holdout_grp["demand"].tolist())
        y_preds.extend(preds)
        models[(sku_id, store_id)] = m

    metrics = evaluate(np.array(y_trues), np.array(y_preds))
    return models, metrics


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def train_xgboost(feat_train: pd.DataFrame, feat_holdout: pd.DataFrame) -> tuple:
    """Train a single XGBoost model on lag+calendar features. Return (model, metrics)."""
    X_train = feat_train[FEATURE_COLS].values.astype(np.float32)
    y_train = feat_train["demand"].values.astype(np.float32)
    X_holdout = feat_holdout[FEATURE_COLS].values.astype(np.float32)
    y_holdout = feat_holdout["demand"].values.astype(np.float32)

    # Chronological validation split — last 10% of training rows
    val_cut = int(len(X_train) * 0.90)
    X_tr, y_tr = X_train[:val_cut], y_train[:val_cut]
    X_val, y_val = X_train[val_cut:], y_train[val_cut:]

    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=20,
        eval_metric="mae",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  XGBoost best iteration: {model.best_iteration}")

    y_pred = model.predict(X_holdout)
    return model, evaluate(y_holdout, y_pred)


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------

class DemandLSTM(nn.Module):
    """2-layer LSTM: (batch, seq_len, 1) → (batch, horizon)."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = HORIZON,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        return self.fc(out[:, -1, :])  # (batch, output_size)


def _build_sequences(
    demand_df: pd.DataFrame, seq_len: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return sliding-window (X, y) arrays with log1p-scaled demand."""
    seqs, targets = [], []
    for _, grp in demand_df.groupby(["sku_id", "store_id"]):
        vals = np.log1p(
            grp.sort_values("date")["demand"].values.astype(np.float32)
        )
        if len(vals) < seq_len + horizon:
            continue
        for i in range(len(vals) - seq_len - horizon + 1):
            seqs.append(vals[i : i + seq_len])
            targets.append(vals[i + seq_len : i + seq_len + horizon])
    return np.array(seqs, dtype=np.float32), np.array(targets, dtype=np.float32)


def train_lstm(
    raw_train: pd.DataFrame,
    raw_holdout: pd.DataFrame,
    seq_len: int = SEQ_LEN,
    horizon: int = HORIZON,
    epochs: int = 20,
    batch_size: int = 256,
) -> tuple:
    """Train LSTM on 28-day sequences → 7-day forecasts. Return (model, metrics)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seqs, targets = _build_sequences(raw_train, seq_len, horizon)
    X = torch.tensor(seqs).unsqueeze(-1)   # (N, seq_len, 1)
    y = torch.tensor(targets)              # (N, horizon)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True, num_workers=0)

    model = DemandLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"  LSTM epoch {epoch + 1:2d}/{epochs}  loss={epoch_loss / len(loader):.4f}")

    # Rolling-horizon holdout evaluation (7-day steps, teacher-forced context)
    model.eval()
    y_trues: list[float] = []
    y_preds: list[float] = []

    for (sku_id, store_id), holdout_grp in raw_holdout.groupby(["sku_id", "store_id"]):
        holdout_vals = (
            holdout_grp.sort_values("date")["demand"].values.astype(np.float32)
        )
        train_vals = (
            raw_train[
                (raw_train["sku_id"] == sku_id) & (raw_train["store_id"] == store_id)
            ]
            .sort_values("date")["demand"]
            .values.astype(np.float32)
        )

        context_log = np.log1p(train_vals[-seq_len:])

        for start in range(0, len(holdout_vals), horizon):
            inp = (
                torch.tensor(context_log)
                .unsqueeze(0).unsqueeze(-1)
                .to(device)
            )
            with torch.no_grad():
                pred_log = model(inp).squeeze().cpu().numpy()

            pred_actual = np.expm1(pred_log)
            actual = holdout_vals[start : start + horizon]
            n = min(horizon, len(actual))

            y_trues.extend(actual[:n].tolist())
            y_preds.extend(pred_actual[:n].tolist())

            # Advance context using real observations (teacher forcing)
            context_log = np.concatenate(
                [context_log[n:], np.log1p(actual[:n])]
            )

    return model.cpu(), evaluate(np.array(y_trues), np.array(y_preds))


# ---------------------------------------------------------------------------
# Prophet MLflow pyfunc wrapper
# ---------------------------------------------------------------------------

class _ProphetPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a {(sku_id, store_id): Prophet} dict as an MLflow pyfunc model."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        with open(context.artifacts["prophet_models"], "rb") as fh:
            self._models: dict = pickle.load(fh)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
    ) -> pd.DataFrame:
        """model_input: DataFrame with columns sku_id, store_id, ds."""
        rows = []
        for _, row in model_input.iterrows():
            key = (str(row["sku_id"]), str(row["store_id"]))
            m = self._models.get(key)
            if m is None:
                rows.append({"ds": row.get("ds"), "yhat": np.nan})
                continue
            future = pd.DataFrame({"ds": [pd.Timestamp(row["ds"])]})
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                forecast = m.predict(future)
            rows.append({"ds": row["ds"], "yhat": float(forecast["yhat"].iloc[0])})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MLflow run logging helpers
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "no-git"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _log_prophet_run(models: dict, metrics: dict, train_rows: int) -> str:
    with mlflow.start_run(run_name=f"prophet_{_ts()}") as run:
        mlflow.log_params({
            "model_type": "prophet",
            "train_rows": train_rows,
            "holdout_weeks": HOLDOUT_WEEKS,
            "n_sku_models": len(models),
            "seasonality_mode": "multiplicative",
            "data_version": _git_hash(),
        })
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_type": "prophet", "mape": f"{metrics['mape']:.4f}"})

        with tempfile.TemporaryDirectory() as tmp:
            pkl = Path(tmp) / "prophet_models.pkl"
            with open(pkl, "wb") as fh:
                pickle.dump(models, fh)
            mlflow.pyfunc.log_model(
                name="model",
                python_model=_ProphetPyfunc(),
                artifacts={"prophet_models": str(pkl)},
            )
        return run.info.run_id


def _log_xgboost_run(model: xgb.XGBRegressor, metrics: dict, train_rows: int) -> str:
    with mlflow.start_run(run_name=f"xgboost_{_ts()}") as run:
        mlflow.log_params({
            "model_type": "xgboost",
            "train_rows": train_rows,
            "holdout_weeks": HOLDOUT_WEEKS,
            "n_estimators": 500,
            "best_iteration": model.best_iteration,
            "max_depth": 6,
            "learning_rate": 0.05,
            "features": ",".join(FEATURE_COLS),
            "data_version": _git_hash(),
        })
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_type": "xgboost", "mape": f"{metrics['mape']:.4f}"})
        mlflow.xgboost.log_model(xgb_model=model, name="model")
        return run.info.run_id


def _log_lstm_run(model: DemandLSTM, metrics: dict, train_rows: int) -> str:
    with mlflow.start_run(run_name=f"lstm_{_ts()}") as run:
        mlflow.log_params({
            "model_type": "lstm",
            "train_rows": train_rows,
            "holdout_weeks": HOLDOUT_WEEKS,
            "seq_len": SEQ_LEN,
            "horizon": HORIZON,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "epochs": 20,
            "batch_size": 256,
            "data_version": _git_hash(),
        })
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_type": "lstm", "mape": f"{metrics['mape']:.4f}"})
        mlflow.pytorch.log_model(pytorch_model=model, name="model")
        return run.info.run_id


# ---------------------------------------------------------------------------
# Champion registration
# ---------------------------------------------------------------------------

def register_best_model(
    run_ids: dict[str, str],
    all_metrics: dict[str, dict],
    set_alias: bool = True,
) -> str:
    """Register the lowest-MAPE run to the Model Registry.

    set_alias=True  (initial manual run): also sets the 'champion' alias immediately.
    set_alias=False (CI/CD run): registers only — promote.py decides the alias.
    """
    print("\n--- Holdout MAPE comparison ---")
    for mtype, m in all_metrics.items():
        print(f"  {mtype:<10}  MAPE={m['mape']:.4f}  RMSE={m['rmse']:.2f}")

    best_type = min(all_metrics, key=lambda t: all_metrics[t]["mape"])
    best_run_id = run_ids[best_type]
    best_mape = all_metrics[best_type]["mape"]
    print(f"\nWinner: {best_type}  (MAPE={best_mape:.4f})")

    mv = mlflow.register_model(
        model_uri=f"runs:/{best_run_id}/model",
        name=REGISTRY_NAME,
    )

    client = mlflow.MlflowClient()
    client.set_model_version_tag(REGISTRY_NAME, mv.version, "model_type", best_type)
    client.set_model_version_tag(REGISTRY_NAME, mv.version, "mape", f"{best_mape:.4f}")
    client.set_model_version_tag(REGISTRY_NAME, mv.version, "data_version", _git_hash())

    if set_alias:
        client.set_registered_model_alias(REGISTRY_NAME, "champion", mv.version)
        client.set_model_version_tag(
            REGISTRY_NAME, mv.version, "promoted_at",
            datetime.now(tz=timezone.utc).isoformat(),
        )
        print(f"Registered as '{REGISTRY_NAME}' version {mv.version} with alias 'champion'")
    else:
        print(
            f"Registered as '{REGISTRY_NAME}' version {mv.version}  "
            f"(alias deferred to promote.py)"
        )
    return best_run_id


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(output_run_id: str | None = None) -> str:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("=" * 60)
    print("=== Loading and splitting data ===")
    raw_train, raw_holdout, feat_train, feat_holdout = load_and_split()

    run_ids: dict[str, str] = {}
    all_metrics: dict[str, dict] = {}

    # ---- Prophet --------------------------------------------------------
    print("\n=== Training Prophet (60 SKU+store models) ===")
    prophet_models, prophet_metrics = train_prophet(raw_train, raw_holdout)
    print(f"  => holdout MAPE={prophet_metrics['mape']:.4f}")
    run_ids["prophet"] = _log_prophet_run(prophet_models, prophet_metrics, len(raw_train))
    all_metrics["prophet"] = prophet_metrics

    # ---- XGBoost --------------------------------------------------------
    print("\n=== Training XGBoost ===")
    xgb_model, xgb_metrics = train_xgboost(feat_train, feat_holdout)
    print(f"  => holdout MAPE={xgb_metrics['mape']:.4f}")
    run_ids["xgboost"] = _log_xgboost_run(xgb_model, xgb_metrics, len(feat_train))
    all_metrics["xgboost"] = xgb_metrics

    # ---- LSTM -----------------------------------------------------------
    print("\n=== Training LSTM ===")
    lstm_model, lstm_metrics = train_lstm(raw_train, raw_holdout)
    print(f"  => holdout MAPE={lstm_metrics['mape']:.4f}")
    run_ids["lstm"] = _log_lstm_run(lstm_model, lstm_metrics, len(raw_train))
    all_metrics["lstm"] = lstm_metrics

    # ---- Register champion ----------------------------------------------
    # In CI/CD (output_run_id provided), skip alias — promote.py decides.
    # On initial manual run (no output_run_id), set alias immediately.
    print("\n=== Registering best model ===")
    best_run_id = register_best_model(run_ids, all_metrics, set_alias=(output_run_id is None))

    if output_run_id:
        p = Path(output_run_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(best_run_id)
        print(f"Best run ID written to {output_run_id}")

    print("=" * 60)
    return best_run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train all models and register champion.")
    parser.add_argument(
        "--output-run-id",
        metavar="FILE",
        help="Write the winning MLflow run ID to this file (for CI/CD pipelines).",
    )
    args = parser.parse_args()
    main(output_run_id=args.output_run_id)
