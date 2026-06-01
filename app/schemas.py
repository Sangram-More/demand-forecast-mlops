"""Pydantic request/response models for the demand forecast API."""

from datetime import date
from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    sku_id: str
    store_id: str
    forecast_date: date
    horizon_days: int = Field(default=7, ge=1, le=28)


class ForecastPoint(BaseModel):
    date: date
    predicted_demand: float
    lower_bound: float
    upper_bound: float


class PredictResponse(BaseModel):
    sku_id: str
    store_id: str
    model_version: str
    model_type: str
    forecast: List[ForecastPoint]
    prediction_latency_ms: float


class BatchPredictRequest(BaseModel):
    requests: List[PredictRequest]


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_latency_ms: float
