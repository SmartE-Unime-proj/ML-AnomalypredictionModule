"""Shared validation for direct HTTP and internal S4T ingestion."""

from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    device_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    timestamp: datetime
    features: dict[str, float]

    @field_validator("timestamp")
    @classmethod
    def aware(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timezone-aware timestamp required")
        return value.astimezone(timezone.utc)

    @field_validator("features", mode="before")
    @classmethod
    def numeric(cls, value):
        if not isinstance(value, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value.values()
        ):
            raise ValueError("Features must be JSON numbers, not strings or booleans")
        return value


class Prediction(BaseModel):
    device_id: str
    timestamp: datetime
    model_version: str
    ingestion: Literal["accepted", "duplicate"]
    status: Literal["ready", "warming_up"]
    accepted_snapshots: int
    history_count: int
    history_required: int
    calibration_count: int
    gap_detected: bool
    prediction: Optional[Literal["earlier_life", "late_life_warning"]] = None
    late_life_probability: Optional[float] = Field(default=None, ge=0, le=1)
    decision_threshold: float


def validate_snapshot(snapshot, names):
    if set(snapshot.features) != set(names):
        raise HTTPException(
            422,
            detail={
                "message": "Expected exactly the 33 model features",
                "missing": sorted(set(names) - set(snapshot.features)),
                "extra": sorted(set(snapshot.features) - set(names)),
            },
        )
    for name, value in snapshot.features.items():
        if name.endswith(("_mean", "_skewness")) and not name.endswith("_abs_mean"):
            continue
        if name == "hv_correlation":
            if not -1.000001 <= value <= 1.000001:
                raise HTTPException(422, "Correlation must be in [-1,1]")
        elif value < 0:
            raise HTTPException(422, "Magnitude/shape/power features must be nonnegative")
        if "bandpower_fraction" in name and value > 1.000001:
            raise HTTPException(422, "Bandpower fractions must be in [0,1]")
        if name.endswith("_hz") and value > 12800:
            raise HTTPException(422, "Spectral centroid exceeds profile Nyquist frequency")
    return snapshot
