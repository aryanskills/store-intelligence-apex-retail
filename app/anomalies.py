"""
Anomaly detection engine.

Detects three anomaly types:
  QUEUE_SPIKE     — billing queue depth exceeds threshold
  CONVERSION_DROP — today's conversion rate drops > 30% vs 7-day rolling avg
  DEAD_ZONE       — a previously active zone has had no visits for 30+ minutes

Each anomaly has: severity (INFO/WARN/CRITICAL) + suggested_action.

Design note: anomalies are detected on-demand per GET request, not via
a background job. This keeps the system stateless and avoids a scheduler
dependency. For 40-store production scale, this would move to a scheduled
Celery/APScheduler task that writes to the anomalies table.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import AnomalyRow, EventRow, VisitorSessionRow
from app.logging_config import get_logger
from app.models import AnomalyRecord, AnomalyResponse, AnomalySeverity, AnomalyType

logger = get_logger("app.anomalies")

# Thresholds
QUEUE_SPIKE_WARN = 5       # visitors in billing zone concurrently
QUEUE_SPIKE_CRITICAL = 10
CONVERSION_DROP_WARN = 0.20    # 20% relative drop
CONVERSION_DROP_CRITICAL = 0.35
DEAD_ZONE_MINUTES = 30
HISTORICAL_DAYS = 7


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def get_anomalies(
    store_id: str,
    db: AsyncSession,
) -> AnomalyResponse:
    """
    Compute active anomalies for the store and return them.
    Also persists newly detected anomalies so they can be audited.
    """
    now = _utcnow()
    anomalies: list[AnomalyRecord] = []

    queue_anomaly = await _check_queue_spike(store_id, db, now)
    if queue_anomaly:
        anomalies.append(queue_anomaly)
        await _persist_anomaly(queue_anomaly, db)

    conversion_anomaly = await _check_conversion_drop(store_id, db, now)
    if conversion_anomaly:
        anomalies.append(conversion_anomaly)
        await _persist_anomaly(conversion_anomaly, db)

    dead_zones = await _check_dead_zones(store_id, db, now)
    for dz in dead_zones:
        anomalies.append(dz)
        await _persist_anomaly(dz, db)

    await db.commit()

    return AnomalyResponse(
        store_id=store_id,
        active_anomalies=anomalies,
        checked_at=now,
    )


# ---------------------------------------------------------------------------
# Queue Spike
# ---------------------------------------------------------------------------

async def _check_queue_spike(
    store_id: str,
    db: AsyncSession,
    now: datetime,
) -> Optional[AnomalyRecord]:
    """
    Count distinct visitors who joined the billing queue in the last 5 minutes
    and have not yet been matched with a transaction (still in queue).
    """
    window = now - timedelta(minutes=5)
    exited_or_abandoned = (
        select(EventRow.visitor_id)
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type.in_(["EXIT", "BILLING_QUEUE_ABANDON"]),
            EventRow.timestamp >= window,
        )
    )
    result = await db.execute(
        select(func.count(func.distinct(EventRow.visitor_id)))
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type == "BILLING_QUEUE_JOIN",
            EventRow.is_staff == False,  # noqa: E712
            EventRow.timestamp >= window,
            EventRow.visitor_id.not_in(exited_or_abandoned),
        )
    )
    queue_depth: int = result.scalar_one() or 0

    if queue_depth < QUEUE_SPIKE_WARN:
        return None

    severity = (
        AnomalySeverity.CRITICAL
        if queue_depth >= QUEUE_SPIKE_CRITICAL
        else AnomalySeverity.WARN
    )

    return AnomalyRecord(
        anomaly_id=str(uuid.uuid4()),
        store_id=store_id,
        anomaly_type=AnomalyType.QUEUE_SPIKE,
        severity=severity,
        detected_at=now,
        description=f"Billing queue depth is {queue_depth} in the last 5 minutes.",
        suggested_action=(
            "Open an additional billing counter immediately."
            if severity == AnomalySeverity.CRITICAL
            else "Monitor billing counter — queue building."
        ),
        metadata={"queue_depth": queue_depth},
    )


# ---------------------------------------------------------------------------
# Conversion Drop
# ---------------------------------------------------------------------------

async def _check_conversion_drop(
    store_id: str,
    db: AsyncSession,
    now: datetime,
) -> Optional[AnomalyRecord]:
    """
    Compare today's conversion rate to 7-day rolling average.
    Flag if it drops by CONVERSION_DROP_WARN or more (relative).
    """
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    async def _conversion_rate(start: datetime, end: datetime) -> float:
        visitors_res = await db.execute(
            select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
            .where(
                VisitorSessionRow.store_id == store_id,
                VisitorSessionRow.is_staff == False,  # noqa: E712
                VisitorSessionRow.entry_at >= start,
                VisitorSessionRow.entry_at < end,
            )
        )
        visitors = visitors_res.scalar_one() or 0
        if visitors == 0:
            return 0.0
        converted_res = await db.execute(
            select(func.count(func.distinct(VisitorSessionRow.visitor_id)))
            .where(
                VisitorSessionRow.store_id == store_id,
                VisitorSessionRow.is_staff == False,  # noqa: E712
                VisitorSessionRow.converted == True,  # noqa: E712
                VisitorSessionRow.entry_at >= start,
                VisitorSessionRow.entry_at < end,
            )
        )
        converted = converted_res.scalar_one() or 0
        return converted / visitors

    today_rate = await _conversion_rate(today_start, now)
    historical_start = today_start - timedelta(days=HISTORICAL_DAYS)
    historical_rate = await _conversion_rate(historical_start, today_start)

    if historical_rate == 0.0:
        # Not enough history — can't compute meaningful drop
        return None

    relative_drop = (historical_rate - today_rate) / historical_rate

    if relative_drop < CONVERSION_DROP_WARN:
        return None

    severity = (
        AnomalySeverity.CRITICAL
        if relative_drop >= CONVERSION_DROP_CRITICAL
        else AnomalySeverity.WARN
    )

    return AnomalyRecord(
        anomaly_id=str(uuid.uuid4()),
        store_id=store_id,
        anomaly_type=AnomalyType.CONVERSION_DROP,
        severity=severity,
        detected_at=now,
        description=(
            f"Conversion rate today ({today_rate:.1%}) is "
            f"{relative_drop:.0%} below the 7-day average ({historical_rate:.1%})."
        ),
        suggested_action=(
            "Escalate to store manager — investigate staffing, promotions, and product availability."
            if severity == AnomalySeverity.CRITICAL
            else "Review today's floor layout and product placement vs recent high-conversion days."
        ),
        metadata={
            "today_rate": round(today_rate, 4),
            "historical_rate": round(historical_rate, 4),
            "relative_drop": round(relative_drop, 4),
        },
    )


# ---------------------------------------------------------------------------
# Dead Zone
# ---------------------------------------------------------------------------

async def _check_dead_zones(
    store_id: str,
    db: AsyncSession,
    now: datetime,
) -> list[AnomalyRecord]:
    """
    Find zones that had visits in the past 24h but have had zero visits
    in the last DEAD_ZONE_MINUTES minutes.
    These are likely camera failures or layout dead spots.
    """
    cutoff = now - timedelta(minutes=DEAD_ZONE_MINUTES)
    day_ago = now - timedelta(hours=24)

    # Zones active in the last 24h
    active_zones_result = await db.execute(
        select(func.distinct(EventRow.zone_id))
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            EventRow.zone_id.is_not(None),
            EventRow.timestamp >= day_ago,
        )
    )
    active_zones = {r[0] for r in active_zones_result}

    # Zones with activity in the last DEAD_ZONE_MINUTES
    recent_zones_result = await db.execute(
        select(func.distinct(EventRow.zone_id))
        .where(
            EventRow.store_id == store_id,
            EventRow.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            EventRow.zone_id.is_not(None),
            EventRow.timestamp >= cutoff,
        )
    )
    recent_zones = {r[0] for r in recent_zones_result}

    dead_zones = active_zones - recent_zones

    records: list[AnomalyRecord] = []
    for zone_id in dead_zones:
        # Find last event in this zone for context
        last_event_result = await db.execute(
            select(EventRow.timestamp)
            .where(
                EventRow.store_id == store_id,
                EventRow.zone_id == zone_id,
                EventRow.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            )
            .order_by(EventRow.timestamp.desc())
            .limit(1)
        )
        last_ts = last_event_result.scalar_one_or_none()
        if last_ts is not None and last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
        gap_min = round((now - last_ts).total_seconds() / 60, 1) if last_ts else None

        records.append(
            AnomalyRecord(
                anomaly_id=str(uuid.uuid4()),
                store_id=store_id,
                anomaly_type=AnomalyType.DEAD_ZONE,
                severity=AnomalySeverity.WARN,
                detected_at=now,
                description=(
                    f"Zone {zone_id} has had no visitor activity for "
                    f"{gap_min or DEAD_ZONE_MINUTES}+ minutes despite earlier activity today."
                ),
                suggested_action=(
                    f"Check camera covering {zone_id}. If camera is healthy, "
                    "inspect zone for layout obstructions or low foot traffic."
                ),
                metadata={"zone_id": zone_id, "last_event_at": last_ts.isoformat() if last_ts else None},
            )
        )

    return records


# ---------------------------------------------------------------------------
# Persistence helper
# ---------------------------------------------------------------------------

async def _persist_anomaly(anomaly: AnomalyRecord, db: AsyncSession) -> None:
    # Avoid inserting duplicate unresolved anomalies of the same type within 5 minutes
    dedup_cutoff = anomaly.detected_at - timedelta(minutes=5)
    existing = await db.execute(
        select(AnomalyRow.id)
        .where(
            AnomalyRow.store_id == anomaly.store_id,
            AnomalyRow.anomaly_type == anomaly.anomaly_type.value,
            AnomalyRow.resolved_at.is_(None),
            AnomalyRow.detected_at >= dedup_cutoff,
        )
        .limit(1)
    )
    if existing.scalar_one_or_none() is not None:
        return

    row = AnomalyRow(
        anomaly_id=anomaly.anomaly_id,
        store_id=anomaly.store_id,
        anomaly_type=anomaly.anomaly_type.value,
        severity=anomaly.severity.value,
        detected_at=anomaly.detected_at,
        description=anomaly.description,
        suggested_action=anomaly.suggested_action,
        extra_json=json.dumps(anomaly.metadata),
    )
    try:
        async with db.begin_nested():
            db.add(row)
            await db.flush()
    except Exception:
        # Duplicate anomaly_id is harmless — ignore
        pass
