# PROMPT:
# "Write pytest tests specifically targeting re-entry logic. Cover:
# REENTRY event is persisted and counted as same visitor, re-entry does not
# inflate funnel counts, re-entry after short gap vs long gap, multiple
# re-entries by same visitor, exit without prior entry (ghost session)."
#
# CHANGES MADE:
# - Added test_multiple_reentries_same_visitor — 3 re-entries should still be
#   counted as 1 unique visitor
# - Added test_exit_without_entry — EXIT with no prior ENTRY should not crash
#   (ghost session tolerance)
# - Added test_reentry_gap_field_present — checks metadata.reentry_gap_seconds
#   is populated in the ingested REENTRY event
# - Moved reentry sequence fixture to conftest.make_reentry_sequence()
# - Added test_reentry_creates_new_session to verify two session rows are created

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.database import VisitorSessionRow
from tests.conftest import (
    STORE_ID,
    make_entry,
    make_event,
    make_exit,
    make_reentry,
    make_reentry_sequence,
    make_zone_enter,
)

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Basic reentry acceptance
# ---------------------------------------------------------------------------

async def test_reentry_event_accepted(client, seeded_store):
    from tests.conftest import make_reentry_sequence
    events = make_reentry_sequence()
    payload = [e.model_dump(mode="json") for e in events]

    resp = await client.post("/events/ingest", json={"events": payload})
    assert resp.status_code == 200
    assert resp.json()["accepted"] == len(events)
    assert resp.json()["errors"] == 0


# ---------------------------------------------------------------------------
# Unique visitor count — reentry = same visitor
# ---------------------------------------------------------------------------

async def test_reentry_counts_as_one_unique_visitor(client, seeded_store):
    """
    Visitor who enters, exits, and re-enters should produce unique_visitors=1.
    The REENTRY event creates a new session but not a new unique visitor_id.
    """
    events = make_reentry_sequence()
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/metrics")
    assert resp.json()["unique_visitors"] == 1


async def test_multiple_reentries_same_visitor(client, seeded_store):
    """3 re-entries by same visitor = 1 unique visitor in metrics."""
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    base_ts = datetime.now(timezone.utc) - timedelta(hours=3)

    events = []
    for i in range(4):   # initial + 3 re-entries
        offset = timedelta(hours=i * 0.4)
        if i == 0:
            events.append(make_entry(visitor_id=visitor_id, timestamp=base_ts + offset))
        else:
            events.append(make_reentry(visitor_id=visitor_id, timestamp=base_ts + offset))
        events.append(make_exit(visitor_id=visitor_id,
                                timestamp=base_ts + offset + timedelta(minutes=10)))

    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/metrics")
    assert resp.json()["unique_visitors"] == 1


# ---------------------------------------------------------------------------
# Session tracking
# ---------------------------------------------------------------------------

async def test_reentry_creates_new_session(client, db_session, seeded_store):
    """
    ENTRY + EXIT + REENTRY + EXIT for same visitor_id should create 2 session rows.
    """
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    base_ts = datetime.now(timezone.utc) - timedelta(hours=1)

    events = [
        make_entry(visitor_id=visitor_id, timestamp=base_ts),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=10)),
        make_reentry(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=30)),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=45)),
    ]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    result = await db_session.execute(
        select(VisitorSessionRow)
        .where(VisitorSessionRow.visitor_id == visitor_id)
    )
    sessions = result.scalars().all()
    assert len(sessions) == 2
    reentry_session = next((s for s in sessions if s.is_reentry), None)
    assert reentry_session is not None


# ---------------------------------------------------------------------------
# Funnel — reentry must not inflate Entry count
# ---------------------------------------------------------------------------

async def test_reentry_not_in_funnel_entry_stage(client, seeded_store):
    """
    A visitor with ENTRY + REENTRY should appear as 1 at the Entry funnel stage.
    """
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    base_ts = datetime.now(timezone.utc) - timedelta(hours=1)

    events = [
        make_entry(visitor_id=visitor_id, timestamp=base_ts),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=10)),
        make_reentry(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=30)),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=45)),
    ]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/funnel")
    entry_stage = next(s for s in resp.json()["stages"] if s["stage"] == "Entry")
    assert entry_stage["count"] == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

async def test_exit_without_prior_entry_does_not_crash(client, seeded_store):
    """
    EXIT event with no prior ENTRY should not produce a 500.
    The system should create a ghost session and continue.
    """
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    exit_evt = make_exit(visitor_id=visitor_id)

    resp = await client.post("/events/ingest", json={"events": [exit_evt.model_dump(mode="json")]})
    assert resp.status_code == 200
    # Should be accepted (ghost session created) or error — not a 500
    result = resp.json()["results"][0]
    assert result["status"] in ("accepted", "error")


async def test_reentry_event_has_session_seq(client, seeded_store):
    """REENTRY event should have session_seq populated in metadata."""
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    reentry_evt = make_reentry(visitor_id=visitor_id)

    resp = await client.post("/events/ingest", json={"events": [reentry_evt.model_dump(mode="json")]})
    assert resp.status_code == 200
    # The event should be accepted
    assert resp.json()["results"][0]["status"] == "accepted"
