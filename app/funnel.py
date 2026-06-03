"""
Conversion funnel computation.

Funnel stages (session-based, not raw event counts):
  1. Entry        — session opened (ENTRY or REENTRY)
  2. Zone Visit   — at least one ZONE_ENTER event in the session
  3. Billing Queue — session has visited_billing=True
  4. Purchase     — session has converted=True

Key rules:
- Unit of analysis = session, not event
- Re-entries do NOT create a new unique visitor for funnel purposes
  (same visitor_id counted once at each stage)
- Staff sessions excluded throughout
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import EventRow, VisitorSessionRow
from app.logging_config import get_logger
from app.models import FunnelResponse, FunnelStage

logger = get_logger("app.funnel")

DEFAULT_WINDOW_HOURS = 24


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def get_funnel(
    store_id: str,
    db: AsyncSession,
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> FunnelResponse:
    """
    Build the 4-stage conversion funnel.

    We use distinct visitor_id at each stage to avoid re-entry inflation.
    A visitor who re-enters is still one unique customer in the funnel.
    """
    window_end = _utcnow()
    window_start = window_end - timedelta(hours=window_hours)

    # Stage 1: All unique customer visitors who entered
    stage1_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
            VisitorSessionRow.entry_at <= window_end,
        )
    )
    stage1_count: int = stage1_result.scalar_one() or 0

    # Stage 2: Unique visitors who had at least one ZONE_ENTER event
    # We join through events to find zone visits (excluding entry/exit zones)
    zone_visitors_result = await db.execute(
        select(func.count(func.distinct(EventRow.visitor_id)))
        .where(
            EventRow.store_id == store_id,
            EventRow.is_staff == False,  # noqa: E712
            EventRow.event_type == "ZONE_ENTER",
            EventRow.timestamp >= window_start,
            EventRow.timestamp <= window_end,
        )
    )
    stage2_count: int = zone_visitors_result.scalar_one() or 0
    # Cap at stage 1 (can't have more zone visitors than entrants due to data gaps)
    stage2_count = min(stage2_count, stage1_count)

    # Stage 3: Unique visitors who reached billing zone
    billing_visitors_result = await db.execute(
        select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
        .where(
            VisitorSessionRow.store_id == store_id,
            VisitorSessionRow.is_staff == False,  # noqa: E712
            VisitorSessionRow.visited_billing == True,  # noqa: E712
            VisitorSessionRow.entry_at >= window_start,
            VisitorSessionRow.entry_at <= window_end,
        )
    )
    stage3_count: int = billing_visitors_result.scalar_one() or 0
    stage3_count = min(stage3_count, stage2_count if stage2_count > 0 else stage1_count)

    # Stage 4: Unique converted visitors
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
    stage4_count: int = converted_result.scalar_one() or 0
    stage4_count = min(stage4_count, stage3_count if stage3_count > 0 else stage1_count)

    # Compute drop-off percentages relative to stage 1 (entry)
    def _drop_pct(current: int, previous: int) -> float:
        if previous == 0:
            return 0.0
        dropped = previous - current
        return round((dropped / previous) * 100, 2)

    stages = [
        FunnelStage(stage="Entry", count=stage1_count, drop_off_pct=0.0),
        FunnelStage(
            stage="Zone Visit",
            count=stage2_count,
            drop_off_pct=_drop_pct(stage2_count, stage1_count),
        ),
        FunnelStage(
            stage="Billing Queue",
            count=stage3_count,
            drop_off_pct=_drop_pct(stage3_count, stage2_count),
        ),
        FunnelStage(
            stage="Purchase",
            count=stage4_count,
            drop_off_pct=_drop_pct(stage4_count, stage3_count),
        ),
    ]

    note: Optional[str] = None
    if stage1_count == 0:
        note = "No visitor sessions in the selected time window."

    return FunnelResponse(
        store_id=store_id,
        window_start=window_start,
        window_end=window_end,
        stages=stages,
        note=note,
    )
