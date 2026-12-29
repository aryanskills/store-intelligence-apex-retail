"""
Event ingestion pipeline.

Responsibilities:
- Validate incoming events (Pydantic already does field validation)
- Deduplicate by event_id (idempotent)
- Persist to events table
- Update visitor_sessions (create / close / reentry)
- Trigger POS correlation for BILLING_QUEUE_ABANDON / session close
- Partial-success: malformed events return errors without aborting the batch
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import DATABASE_URL, AnomalyRow, EventRow, TransactionRow, VisitorSessionRow
from app.logging_config import get_logger
from app.models import (
    AnomalySeverity,
    AnomalyType,
    EventType,
    IngestEventResult,
    StoreEvent,
)

logger = get_logger("app.ingestion")

BILLING_ZONES = {"BILLING", "CASH_COUNTER", "CHECKOUT", "POS", "BILLING_AREA"}
# How far back we look to correlate a POS transaction to a billing zone visit (seconds)
POS_CORRELATION_WINDOW_SECONDS = 300  # 5 minutes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _is_billing_zone(zone_id: Optional[str]) -> bool:
    if not zone_id:
        return False
    return zone_id.upper() in BILLING_ZONES or "BILLING" in zone_id.upper() or "CASH" in zone_id.upper()


def _upsert_supported() -> bool:
    """Check if we're on PostgreSQL (which supports ON CONFLICT DO NOTHING natively)."""
    return DATABASE_URL.startswith("postgresql")


# ---------------------------------------------------------------------------
# Core ingestion function
# ---------------------------------------------------------------------------

async def ingest_events(
    events: list[StoreEvent],
    db: AsyncSession,
) -> list[IngestEventResult]:
    """
    Ingest a batch of events.
    Returns one result per event: accepted | duplicate | error.
    """
    results: list[IngestEventResult] = []

    for event in events:
        try:
            async with db.begin_nested():
                result = await _ingest_single(event, db)
            results.append(result)
        except Exception as exc:
            logger.exception("Unexpected error ingesting event", extra={"event_id": event.event_id})
            results.append(
                IngestEventResult(event_id=event.event_id, status="error", error=str(exc))
            )

    await db.commit()
    return results


async def _ingest_single(event: StoreEvent, db: AsyncSession) -> IngestEventResult:
    """Process one event atomically."""
    if not event.store_id or not event.store_id.strip():
        raise ValueError("store_id must not be empty")

    # 1. Idempotency check — skip if already stored
    existing = await db.execute(
        select(EventRow.id).where(EventRow.event_id == event.event_id)
    )
    if existing.scalar_one_or_none() is not None:
        return IngestEventResult(event_id=event.event_id, status="duplicate")

    # 2. Persist the event row
    row = EventRow(
        event_id=event.event_id,
        store_id=event.store_id,
        camera_id=event.camera_id,
        visitor_id=event.visitor_id,
        event_type=event.event_type.value,
        timestamp=event.timestamp,
        zone_id=event.zone_id,
        dwell_ms=event.dwell_ms,
        is_staff=event.is_staff,
        confidence=event.confidence,
        meta_queue_depth=event.metadata.queue_depth,
        meta_sku_zone=event.metadata.sku_zone,
        meta_session_seq=event.metadata.session_seq,
        meta_group_id=event.metadata.group_id,
        meta_group_size=event.metadata.group_size,
        meta_gender_pred=event.metadata.gender_pred,
        meta_age_bucket=event.metadata.age_bucket,
        meta_reentry_gap_seconds=event.metadata.reentry_gap_seconds,
        ingested_at=_utcnow(),
    )
    db.add(row)
    await db.flush()

    # 3. Session management (skip staff for customer metrics but still track)
    await _update_session(event, db)

    return IngestEventResult(event_id=event.event_id, status="accepted")


# ---------------------------------------------------------------------------
# Session state machine
# ---------------------------------------------------------------------------

async def _update_session(event: StoreEvent, db: AsyncSession) -> None:
    """
    Maintain visitor_sessions based on the event type.

    State machine:
      ENTRY / REENTRY  → open (or reopen) a session
      EXIT             → close the current open session
      ZONE_ENTER       → update visited_billing if billing zone
      BILLING_QUEUE_JOIN → mark visited_billing
      BILLING_QUEUE_ABANDON → record abandonment (no conversion)
    """
    et = event.event_type

    if et in (EventType.ENTRY, EventType.REENTRY):
        await _open_session(event, db)

    elif et == EventType.EXIT:
        await _close_session(event, db)

    elif et in (EventType.ZONE_ENTER, EventType.BILLING_QUEUE_JOIN):
        if _is_billing_zone(event.zone_id):
            await _mark_billing_visit(event, db)

    elif et == EventType.BILLING_QUEUE_ABANDON:
        # Visitor left billing without purchase — already handled by POS correlation
        # Just ensure session is updated
        await _mark_billing_visit(event, db)


async def _open_session(event: StoreEvent, db: AsyncSession) -> None:
    """Create a new session row for ENTRY or REENTRY."""
    session_id = str(uuid.uuid4())
    session = VisitorSessionRow(
        session_id=session_id,
        store_id=event.store_id,
        visitor_id=event.visitor_id,
        entry_at=event.timestamp,
        is_staff=event.is_staff,
        is_reentry=(event.event_type == EventType.REENTRY),
        visited_billing=False,
        converted=False,
        total_dwell_ms=0,
        group_id=event.metadata.group_id,
    )
    db.add(session)
    await db.flush()
    logger.debug("Opened session", extra={
        "session_id": session_id,
        "visitor_id": event.visitor_id,
        "is_reentry": session.is_reentry,
    })


async def _close_session(event: StoreEvent, db: AsyncSession) -> None:
    """Close the most recent open session for this visitor."""
    result = await db.execute(
        select(VisitorSessionRow)
        .where(
            VisitorSessionRow.visitor_id == event.visitor_id,
            VisitorSessionRow.store_id == event.store_id,
            VisitorSessionRow.exit_at.is_(None),
        )
        .order_by(VisitorSessionRow.entry_at.desc())
        .limit(1)
    )
    session = result.scalar_one_or_none()
    if session is None:
        # EXIT without matching ENTRY — create a ghost session for data completeness
        session = VisitorSessionRow(
            session_id=str(uuid.uuid4()),
            store_id=event.store_id,
            visitor_id=event.visitor_id,
            entry_at=event.timestamp,
            is_staff=event.is_staff,
        )
        db.add(session)
        await db.flush()

    session.exit_at = event.timestamp
    dwell = int((_ensure_utc(event.timestamp) - _ensure_utc(session.entry_at)).total_seconds() * 1000)
    session.total_dwell_ms = max(0, dwell)

    # Check if visitor was in billing zone → attempt POS correlation
    if session.visited_billing and not session.is_staff:
        await _try_correlate_transaction(session, event.timestamp, db)

    await db.flush()


async def _mark_billing_visit(event: StoreEvent, db: AsyncSession) -> None:
    """Mark the current session as having visited the billing zone."""
    result = await db.execute(
        select(VisitorSessionRow)
        .where(
            VisitorSessionRow.visitor_id == event.visitor_id,
            VisitorSessionRow.store_id == event.store_id,
            VisitorSessionRow.exit_at.is_(None),
        )
        .order_by(VisitorSessionRow.entry_at.desc())
        .limit(1)
    )
    session = result.scalar_one_or_none()
    if session:
        session.visited_billing = True
        await db.flush()


# ---------------------------------------------------------------------------
# POS Correlation
# ---------------------------------------------------------------------------

async def _try_correlate_transaction(
    session: VisitorSessionRow,
    exit_time: datetime,
    db: AsyncSession,
) -> None:
    """
    Correlation rule (from spec):
      A visitor converts if they were in the billing zone in the 5-minute window
      BEFORE a POS transaction timestamp.

    We look for any uncorrelated transaction for this store within the window.
    """
    window_start = exit_time
    # The visitor must have been in billing before the transaction
    # So transaction.timestamp must be AFTER the billing zone visit started
    # We use exit_time as a proxy: look for transactions within ±5 min
    from sqlalchemy import and_

    result = await db.execute(
        select(TransactionRow)
        .where(
            and_(
                TransactionRow.store_id == session.store_id,
                TransactionRow.matched_session_id.is_(None),
                # Transaction must be within 5 min after billing zone entry
                TransactionRow.timestamp >= _ensure_utc(exit_time),
                TransactionRow.timestamp
                <= _ensure_utc(exit_time) + timedelta(seconds=POS_CORRELATION_WINDOW_SECONDS),
            )
        )
        .order_by(TransactionRow.timestamp.asc())
        .limit(1)
    )
    txn = result.scalar_one_or_none()

    if txn is None:
        # Try: transaction came slightly before exit (visitor paid then walked out)
        result2 = await db.execute(
            select(TransactionRow)
            .where(
                TransactionRow.store_id == session.store_id,
                TransactionRow.matched_session_id.is_(None),
                TransactionRow.timestamp >= _ensure_utc(exit_time) - timedelta(seconds=POS_CORRELATION_WINDOW_SECONDS),
                TransactionRow.timestamp <= _ensure_utc(exit_time),
            )
            .order_by(TransactionRow.timestamp.desc())
            .limit(1)
        )
        txn = result2.scalar_one_or_none()

    if txn:
        session.converted = True
        txn.matched_visitor_id = session.visitor_id
        txn.matched_session_id = session.session_id
        logger.info(
            "Conversion attributed",
            extra={
                "visitor_id": session.visitor_id,
                "transaction_id": txn.transaction_id,
                "session_id": session.session_id,
            },
        )


# ---------------------------------------------------------------------------
# POS transaction ingestion (called from admin endpoint or data loader)
# ---------------------------------------------------------------------------

async def ingest_transaction(
    transaction_id: str,
    store_id: str,
    timestamp: datetime,
    basket_value_inr: Optional[float],
    db: AsyncSession,
) -> bool:
    """
    Upsert a POS transaction.
    Returns True if newly inserted, False if duplicate.
    """
    existing = await db.execute(
        select(TransactionRow.id).where(TransactionRow.transaction_id == transaction_id)
    )
    if existing.scalar_one_or_none() is not None:
        return False

    txn = TransactionRow(
        transaction_id=transaction_id,
        store_id=store_id,
        timestamp=timestamp,
        basket_value_inr=basket_value_inr,
    )
    db.add(txn)
    await db.flush()

    # Retroactively correlate if there is a recent billing visitor
    await _retroactive_correlate(txn, db)
    await db.commit()
    return True


async def _retroactive_correlate(txn: TransactionRow, db: AsyncSession) -> None:
    """
    When a transaction arrives, try to match it against sessions that visited billing
    in the prior 5 minutes but haven't been converted yet.
    """
    from sqlalchemy import and_

    window_start = _ensure_utc(txn.timestamp) - timedelta(seconds=POS_CORRELATION_WINDOW_SECONDS)

    result = await db.execute(
        select(VisitorSessionRow)
        .where(
            and_(
                VisitorSessionRow.store_id == txn.store_id,
                VisitorSessionRow.visited_billing == True,  # noqa: E712
                VisitorSessionRow.converted == False,  # noqa: E712
                VisitorSessionRow.is_staff == False,  # noqa: E712
                VisitorSessionRow.entry_at >= window_start,
            )
        )
        .order_by(VisitorSessionRow.entry_at.desc())
        .limit(1)
    )
    session = result.scalar_one_or_none()
    if session:
        session.converted = True
        txn.matched_visitor_id = session.visitor_id
        txn.matched_session_id = session.session_id
