"""
Health endpoint.

Returns:
- service status
- database connectivity
- per-store feed status with STALE_FEED warning when lag > 10 minutes
- latest event timestamp across all stores
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import EventRow, StoreRow, check_db_health
from app.logging_config import get_logger
from app.models import HealthResponse, StoreFeedStatus

logger = get_logger("app.health")

STALE_FEED_THRESHOLD_SECONDS = 600  # 10 minutes


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def get_health(db: AsyncSession) -> HealthResponse:
    now = _utcnow()

    # Database ping
    db_ok = await check_db_health()
    db_status = "connected" if db_ok else "disconnected"
    service_status = "healthy" if db_ok else "degraded"

    store_feeds: list[StoreFeedStatus] = []

    if db_ok:
        # Get all known stores
        stores_result = await db.execute(select(StoreRow.store_id))
        store_ids = [r[0] for r in stores_result]

        # If no stores registered, check events table for unique store IDs
        if not store_ids:
            stores_from_events = await db.execute(
                select(func.distinct(EventRow.store_id))
            )
            store_ids = [r[0] for r in stores_from_events]

        for store_id in store_ids:
            feed_status = await _get_store_feed_status(store_id, db, now)
            store_feeds.append(feed_status)

    return HealthResponse(
        status=service_status,
        database=db_status,
        checked_at=now,
        store_feeds=store_feeds,
    )


async def _get_store_feed_status(
    store_id: str,
    db: AsyncSession,
    now: datetime,
) -> StoreFeedStatus:
    result = await db.execute(
        select(func.max(EventRow.timestamp))
        .where(EventRow.store_id == store_id)
    )
    last_event_at: datetime | None = result.scalar_one_or_none()

    if last_event_at is None:
        return StoreFeedStatus(
            store_id=store_id,
            last_event_at=None,
            lag_seconds=None,
            status="NO_DATA",
        )

    # Ensure timezone-aware comparison
    if last_event_at.tzinfo is None:
        last_event_at = last_event_at.replace(tzinfo=timezone.utc)

    lag_seconds = (now - last_event_at).total_seconds()
    status = "STALE" if lag_seconds > STALE_FEED_THRESHOLD_SECONDS else "LIVE"

    return StoreFeedStatus(
        store_id=store_id,
        last_event_at=last_event_at,
        lag_seconds=round(lag_seconds, 1),
        status=status,
    )
