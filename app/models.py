"""
Pydantic V2 models for event ingestion, validation, and API responses.
All event types from the challenge spec are represented here.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class AnomalySeverity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class AnomalyType(str, Enum):
    QUEUE_SPIKE = "QUEUE_SPIKE"
    CONVERSION_DROP = "CONVERSION_DROP"
    DEAD_ZONE = "DEAD_ZONE"
    STALE_FEED = "STALE_FEED"


# ---------------------------------------------------------------------------
# Event Metadata
# ---------------------------------------------------------------------------

class EventMetadata(BaseModel):
    queue_depth: Optional[int] = Field(None, ge=0)
    sku_zone: Optional[str] = None
    session_seq: int = Field(default=1, ge=1)
    group_id: Optional[str] = None
    group_size: Optional[int] = Field(None, ge=1)
    gender_pred: Optional[str] = None
    age_bucket: Optional[str] = None
    is_face_hidden: bool = False
    reentry_gap_seconds: Optional[float] = None   # populated for REENTRY events
    camera_transition: Optional[str] = None       # e.g. "CAM_ENTRY_01->CAM_FLOOR_01"

    model_config = {"extra": "allow"}


# ---------------------------------------------------------------------------
# Core Event Model
# ---------------------------------------------------------------------------

class StoreEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: EventType
    timestamp: datetime
    zone_id: Optional[str] = None
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("event_id")
    @classmethod
    def validate_uuid(cls, v: str) -> str:
        try:
            uuid.UUID(v)
        except ValueError as exc:
            raise ValueError(f"event_id must be a valid UUID v4, got: {v}") from exc
        return v

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_timestamp(cls, v: Any) -> datetime:
        if isinstance(v, datetime):
            return v
        if isinstance(v, str):
            # Accept both with and without trailing Z
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        raise ValueError(f"Cannot parse timestamp: {v}")

    @model_validator(mode="after")
    def validate_zone_consistency(self) -> "StoreEvent":
        zone_required = {
            EventType.ZONE_ENTER,
            EventType.ZONE_EXIT,
            EventType.ZONE_DWELL,
            EventType.BILLING_QUEUE_JOIN,
            EventType.BILLING_QUEUE_ABANDON,
        }
        if self.event_type in zone_required and not self.zone_id:
            raise ValueError(f"zone_id is required for event_type={self.event_type}")
        if self.event_type == EventType.BILLING_QUEUE_JOIN:
            if self.metadata.queue_depth is None:
                raise ValueError("queue_depth required in metadata for BILLING_QUEUE_JOIN")
        return self

    model_config = {"json_schema_extra": {
        "example": {
            "event_id": "550e8400-e29b-41d4-a716-446655440000",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_c8a2f1",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:22:10Z",
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.91,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1},
        }
    }}


# ---------------------------------------------------------------------------
# Ingestion Request / Response
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    events: list[StoreEvent] = Field(..., min_length=1, max_length=500)


class IngestEventResult(BaseModel):
    event_id: str
    status: str          # "accepted" | "duplicate" | "error"
    error: Optional[str] = None


class IngestResponse(BaseModel):
    accepted: int
    duplicates: int
    errors: int
    results: list[IngestEventResult]


# ---------------------------------------------------------------------------
# Metrics Response
# ---------------------------------------------------------------------------

class ZoneDwellMetric(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class StoreMetrics(BaseModel):
    store_id: str
    window_start: datetime
    window_end: datetime
    unique_visitors: int
    converted_visitors: int
    conversion_rate: float          # 0.0–1.0
    avg_dwell_ms: float
    zone_dwell: list[ZoneDwellMetric]
    current_queue_depth: int
    abandonment_rate: float         # 0.0–1.0
    staff_excluded_count: int


# ---------------------------------------------------------------------------
# Funnel Response
# ---------------------------------------------------------------------------

class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float             # % that dropped off before this stage


class FunnelResponse(BaseModel):
    store_id: str
    window_start: datetime
    window_end: datetime
    stages: list[FunnelStage]
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# Heatmap Response
# ---------------------------------------------------------------------------

class HeatmapZone(BaseModel):
    zone_id: str
    visit_count: int
    avg_dwell_ms: float
    normalized_score: float         # 0–100


class HeatmapResponse(BaseModel):
    store_id: str
    zones: list[HeatmapZone]
    data_confidence: str            # "HIGH" | "LOW"
    session_count: int


# ---------------------------------------------------------------------------
# Anomaly Response
# ---------------------------------------------------------------------------

class AnomalyRecord(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    store_id: str
    anomaly_type: AnomalyType
    severity: AnomalySeverity
    detected_at: datetime
    description: str
    suggested_action: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnomalyResponse(BaseModel):
    store_id: str
    active_anomalies: list[AnomalyRecord]
    checked_at: datetime


# ---------------------------------------------------------------------------
# Health Response
# ---------------------------------------------------------------------------

class StoreFeedStatus(BaseModel):
    store_id: str
    last_event_at: Optional[datetime]
    lag_seconds: Optional[float]
    status: str                     # "LIVE" | "STALE" | "NO_DATA"


class HealthResponse(BaseModel):
    service: str = "store-intelligence-api"
    status: str                     # "healthy" | "degraded" | "unhealthy"
    database: str                   # "connected" | "disconnected"
    checked_at: datetime
    store_feeds: list[StoreFeedStatus]
    version: str = "1.0.0"
