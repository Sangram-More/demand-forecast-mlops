"""Pydantic request/response models for the demand forecast API."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    sku_id: str = Field(examples=["SKU_001"])
    store_id: str = Field(examples=["S01"])
    forecast_date: date = Field(
        description="First day to forecast. Only data before this date is used (as-of semantics). "
                    "Up to 28 days after the last observed date.",
        examples=["2024-01-01"],
    )
    horizon_days: int = Field(default=7, ge=1, le=28)
    planned_promotions: list[date] = Field(
        default_factory=list,
        description="Dates inside the horizon with a planned promotion (what-if analysis).",
    )
    planned_price: float | None = Field(
        default=None, gt=0, description="Planned shelf price for the horizon (default: recent regular price)."
    )


class ForecastPoint(BaseModel):
    date: date
    predicted_demand: float
    lower_bound: float = Field(description="Lower end of the conformal prediction interval")
    upper_bound: float = Field(description="Upper end of the conformal prediction interval")


class PredictResponse(BaseModel):
    sku_id: str
    store_id: str
    model_version: str
    model_type: str
    interval_coverage: float = Field(description="Nominal coverage of the prediction interval")
    forecast: list[ForecastPoint]
    prediction_latency_ms: float


class BatchPredictRequest(BaseModel):
    requests: list[PredictRequest] = Field(min_length=1, max_length=200)


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_latency_ms: float


class ModelSummary(BaseModel):
    version: str
    model_type: str
    run_id: str
    backtest_mape: float | None = None
    backtest_wape: float | None = None
    interval_coverage_90: float | None = None
    mape_by_horizon: dict[str, float] = {}


class ModelInfoResponse(BaseModel):
    champion: ModelSummary | None
    challenger: ModelSummary | None
    shadow_enabled: bool
    data_start: date | None
    data_end: date | None
    n_series: int
