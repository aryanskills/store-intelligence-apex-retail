"""
Zone heatmap computation.

Returns per-zone visit frequency and average dwell, normalised to 0-100.
If fewer than 20 sessions exist, data_confidence="LOW" is flagged in the response.

Normalisation approach:
  score = (zone_visit_count / max_zone_count) * 0.6 + (avg_dwell / max_avg_dwell) * 0.4
  then scaled to 0–100.

Weighting: visit frequency matters more than dwell for heatmap rendering.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import EventRow, VisitorSessionRow
from app.logging_config import get_logger
from app.models import HeatmapResponse, HeatmapZone

logger = get_logger("app.heatmap")

LOW_CONFIDENCE_THRESHOLD = 20
DEFAULT_WINDOW_HOURS = 24


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def get_heatmap(
    store_id: str,
    db: AsyncSession,
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> HeatmapResponse:
    window_end = _utcnow()
    window_start = window_end - timedelta(hours=window_hours)

    # Count total customer sessions for confidence check
    session_count_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
        )
    )
    session_count: int = session_count_result.scalar_one() or 0

    # Per-zone aggregation from ZONE_ENTER + ZONE_DWELL events
    zone_rows = await db.execute(
        select(
            EventRow.zone_id,
            func.count(func.distinct(EventRow.visitor_id)).label("visit_count"),
            func.avg(EventRow.dwell_ms).label("avg_dwell"),
        )
        .where(
            EventRow.store_id == store_id,
            EventRow.is_staff == False,  # noqa: E712
            EventRow.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            EventRow.zone_id.is_not(None),
            EventRow.timestamp >= window_start,
        )
        .group_by(EventRow.zone_id)
        .order_by(func.count(func.distinct(EventRow.visitor_id)).desc())
    )

    raw_zones = [
        {
            "zone_id": r.zone_id,
            "visit_count": int(r.visit_count or 0),
            "avg_dwell_ms": float(r.avg_dwell or 0.0),
        }
        for r in zone_rows
        if r.zone_id
    ]

    # Normalise to 0–100
    if raw_zones:
        max_visits = max(z["visit_count"] for z in raw_zones) or 1
        max_dwell = max(z["avg_dwell_ms"] for z in raw_zones) or 1
        zones = [
            HeatmapZone(
                zone_id=z["zone_id"],
                visit_count=z["visit_count"],
                avg_dwell_ms=z["avg_dwell_ms"],
                normalized_score=round(
                    (
                        (z["visit_count"] / max_visits) * 0.6
                        + (z["avg_dwell_ms"] / max_dwell) * 0.4
                    )
                    * 100,
                    1,
                ),
            )
            for z in raw_zones
        ]
    else:
        zones = []

    data_confidence = "LOW" if session_count < LOW_CONFIDENCE_THRESHOLD else "HIGH"

    return HeatmapResponse(
        store_id=store_id,
        zones=zones,
        data_confidence=data_confidence,
        session_count=session_count,
    )
