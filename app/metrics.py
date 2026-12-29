"""
Real-time store metrics computation.

Key metric: Conversion Rate = converted_sessions / total_customer_sessions
Staff sessions are always excluded.
Handles zero-purchase stores safely (returns 0.0, not null).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import EventRow, TransactionRow, VisitorSessionRow
from app.logging_config import get_logger
from app.models import StoreMetrics, ZoneDwellMetric

logger = get_logger("app.metrics")

DEFAULT_WINDOW_HOURS = 24


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def get_store_metrics(
    store_id: str,
    db: AsyncSession,
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> StoreMetrics:
    """
    Compute real-time metrics for a store over the last `window_hours`.
    All computation runs directly against the DB — no cache layer.
    """
    window_end = _utcnow()
    window_start = window_end - timedelta(hours=window_hours)

    # ---------------------------------------------------------------------------
    # Unique customer visitors (sessions, excluding staff, excluding reentries
    # as separate visitors — same visitor_id counts once)
    # ---------------------------------------------------------------------------
    unique_visitors_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
            VisitorSessionRow.entry_at <= window_end,
        )
    )
    unique_visitors: int = unique_visitors_result.scalar_one() or 0

    # ---------------------------------------------------------------------------
    # Converted visitors (distinct visitor_ids with at least one converted session)
    # ---------------------------------------------------------------------------
    converted_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.converted == True,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
            VisitorSessionRow.entry_at <= window_end,
        )
    )
    converted_visitors: int = converted_result.scalar_one() or 0

    # Safe division — zero-purchase stores return 0.0, not null
    conversion_rate = (
        round(converted_visitors / unique_visitors, 4) if unique_visitors > 0 else 0.0
    )

    # ---------------------------------------------------------------------------
    # Average dwell (across all customer sessions with exit timestamps)
    # ---------------------------------------------------------------------------
    avg_dwell_result = await db.execute(
        select(func.avg(VisitorSessionRow.total_dwell_ms))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.exit_at.is_not(None),
            VisitorSessionRow.entry_at >= window_start,
        )
    )
    avg_dwell_ms: float = float(avg_dwell_result.scalar_one() or 0.0)

    # ---------------------------------------------------------------------------
    # Per-zone dwell (from ZONE_DWELL events)
    # ---------------------------------------------------------------------------
    zone_dwell_rows = await db.execute(
        select(
            EventRow.zone_id,
            func.avg(EventRow.dwell_ms).label("avg_dwell"),
            func.count(EventRow.id).label("visit_count"),
        )
        .where(
            EventRow.store_id == store_id,
            EventRow.is_staff == False,  # noqa: E712
            EventRow.event_type == "ZONE_DWELL",
            EventRow.zone_id.is_not(None),
            EventRow.timestamp >= window_start,
        )
        .group_by(EventRow.zone_id)
    )
    zone_dwell: list[ZoneDwellMetric] = [
        ZoneDwellMetric(
            zone_id=r.zone_id,
            avg_dwell_ms=float(r.avg_dwell or 0),
            visit_count=int(r.visit_count),
        )
        for r in zone_dwell_rows
    ]

    # ---------------------------------------------------------------------------
    # Current queue depth (active non-staff visitors in billing who haven't exited)
    # ---------------------------------------------------------------------------
    queue_cutoff = window_end - timedelta(minutes=30)
    exited_or_abandoned = (
        select(EventRow.visitor_id)
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type.in_(["EXIT", "BILLING_QUEUE_ABANDON"]),
            EventRow.timestamp >= queue_cutoff,
        )
    )
    billing_zone_occupants = await db.execute(
        select(func.count(func.distinct(EventRow.visitor_id)))
        .where(
            EventRow.store_id == store_id,
            EventRow.is_staff == False,  # noqa: E712
            EventRow.event_type == "BILLING_QUEUE_JOIN",
            EventRow.timestamp >= queue_cutoff,
            EventRow.visitor_id.not_in(exited_or_abandoned),
        )
    )
    current_queue_depth: int = int(billing_zone_occupants.scalar_one() or 0)

    # ---------------------------------------------------------------------------
    # Abandonment rate (BILLING_QUEUE_ABANDON / BILLING_QUEUE_JOIN)
    # ---------------------------------------------------------------------------
    join_result = await db.execute(
        select(func.count(EventRow.id))
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type == "BILLING_QUEUE_JOIN",
            EventRow.is_staff == False,  # noqa: E712
            EventRow.timestamp >= window_start,
        )
    )
    abandon_result = await db.execute(
        select(func.count(EventRow.id))
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type == "BILLING_QUEUE_ABANDON",
            EventRow.is_staff == False,  # noqa: E712
            EventRow.timestamp >= window_start,
        )
    )
    queue_joins: int = int(join_result.scalar_one() or 0)
    queue_abandons: int = int(abandon_result.scalar_one() or 0)
    abandonment_rate = (
        round(queue_abandons / queue_joins, 4) if queue_joins > 0 else 0.0
    )

    # ---------------------------------------------------------------------------
    # Staff count excluded (for transparency)
    # ---------------------------------------------------------------------------
    staff_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == True,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
        )
    )
    staff_count: int = int(staff_result.scalar_one() or 0)

    return StoreMetrics(
        store_id=store_id,
        window_start=window_start,
        window_end=window_end,
        unique_visitors=unique_visitors,
        converted_visitors=converted_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_ms=avg_dwell_ms,
        zone_dwell=zone_dwell,
        current_queue_depth=current_queue_depth,
        abandonment_rate=abandonment_rate,
        staff_excluded_count=staff_count,
    )
