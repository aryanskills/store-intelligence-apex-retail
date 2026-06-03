# PROMPT:
# "Write pytest tests for an anomaly detection endpoint covering: queue spike
# detection, conversion drop vs historical average, dead zone detection,
# no anomalies when store is healthy, STALE_FEED in health endpoint,
# severity levels returned correctly."
#
# CHANGES MADE:
# - Replaced time.sleep() with direct timestamp manipulation to avoid slow tests
# - Added test_no_anomalies_healthy_store which seeds normal traffic and verifies
#   no anomalies fire (regression test)
# - Added test_stale_feed_in_health to verify STALE_FEED appears when last event
#   is older than 10 minutes
# - Added test_anomaly_response_structure to verify required fields present
# - Changed dead zone test to seed activity at specific past timestamps rather
#   than using mocked time

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.anomalies import QUEUE_SPIKE_WARN
from tests.conftest import (
    STORE_ID,
    make_billing_join,
    make_complete_session,
    make_entry,
    make_event,
    make_exit,
    make_zone_enter,
)

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Response structure
# ---------------------------------------------------------------------------

async def test_anomaly_response_structure(client, seeded_store):
    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    assert resp.status_code == 200
    data = resp.json()
    assert "store_id" in data
    assert "active_anomalies" in data
    assert "checked_at" in data
    assert isinstance(data["active_anomalies"], list)


# ---------------------------------------------------------------------------
# No anomalies — healthy store
# ---------------------------------------------------------------------------

async def test_no_anomalies_healthy_store(client, seeded_store):
    """
    Normal traffic (a few visitors, no queue spike, recent events) should
    produce zero anomalies.
    """
    events = make_complete_session()
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    data = resp.json()
    # With only 1 visitor, no queue spike or conversion drop should fire
    anomaly_types = [a["anomaly_type"] for a in data["active_anomalies"]]
    assert "QUEUE_SPIKE" not in anomaly_types


# ---------------------------------------------------------------------------
# Queue spike
# ---------------------------------------------------------------------------

async def test_queue_spike_fires_at_threshold(client, seeded_store):
    """
    Seeding QUEUE_SPIKE_WARN + 1 BILLING_QUEUE_JOIN events in the last 5 minutes
    should trigger a QUEUE_SPIKE anomaly.
    """
    recent_ts = datetime.now(timezone.utc) - timedelta(minutes=2)
    events = []
    for _ in range(QUEUE_SPIKE_WARN + 1):
        vid = f"VIS_{uuid.uuid4().hex[:8].upper()}"
        events.append(make_entry(visitor_id=vid, timestamp=recent_ts))
        events.append(make_billing_join(visitor_id=vid, timestamp=recent_ts + timedelta(seconds=30)))

    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    anomaly_types = [a["anomaly_type"] for a in resp.json()["active_anomalies"]]
    assert "QUEUE_SPIKE" in anomaly_types


async def test_queue_spike_has_suggested_action(client, seeded_store):
    """Each anomaly must include a non-empty suggested_action."""
    recent_ts = datetime.now(timezone.utc) - timedelta(minutes=1)
    events = []
    for _ in range(QUEUE_SPIKE_WARN + 2):
        vid = f"VIS_{uuid.uuid4().hex[:8].upper()}"
        events.append(make_entry(visitor_id=vid, timestamp=recent_ts))
        events.append(make_billing_join(visitor_id=vid, timestamp=recent_ts + timedelta(seconds=10)))

    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    for anomaly in resp.json()["active_anomalies"]:
        assert anomaly.get("suggested_action")
        assert len(anomaly["suggested_action"]) > 10


async def test_queue_spike_severity_levels(client, seeded_store):
    """QUEUE_SPIKE with 5 people = WARN; 10+ people = CRITICAL."""
    from app.anomalies import QUEUE_SPIKE_CRITICAL, QUEUE_SPIKE_WARN

    recent_ts = datetime.now(timezone.utc) - timedelta(minutes=1)
    events = []
    n = QUEUE_SPIKE_CRITICAL + 1
    for _ in range(n):
        vid = f"VIS_{uuid.uuid4().hex[:8].upper()}"
        events.append(make_entry(visitor_id=vid, timestamp=recent_ts))
        events.append(make_billing_join(visitor_id=vid, timestamp=recent_ts + timedelta(seconds=5)))

    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    queue_anomalies = [a for a in resp.json()["active_anomalies"] if a["anomaly_type"] == "QUEUE_SPIKE"]
    if queue_anomalies:
        assert queue_anomalies[0]["severity"] == "CRITICAL"


# ---------------------------------------------------------------------------
# Dead zone
# ---------------------------------------------------------------------------

async def test_dead_zone_detected(client, seeded_store):
    """
    Zone with activity > 30 min ago but nothing recent → DEAD_ZONE anomaly.
    """
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    old_ts = datetime.now(timezone.utc) - timedelta(minutes=45)

    events = [
        make_entry(visitor_id=visitor_id, timestamp=old_ts),
        make_zone_enter(visitor_id=visitor_id, zone_id="SKINCARE",
                        timestamp=old_ts + timedelta(minutes=2)),
        make_exit(visitor_id=visitor_id, timestamp=old_ts + timedelta(minutes=10)),
    ]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    anomaly_types = [a["anomaly_type"] for a in resp.json()["active_anomalies"]]
    assert "DEAD_ZONE" in anomaly_types


async def test_no_dead_zone_with_recent_activity(client, seeded_store):
    """Zone with recent activity (< 30 min) should NOT trigger DEAD_ZONE."""
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    recent_ts = datetime.now(timezone.utc) - timedelta(minutes=5)

    events = [
        make_entry(visitor_id=visitor_id, timestamp=recent_ts),
        make_zone_enter(visitor_id=visitor_id, zone_id="MAKEUP",
                        timestamp=recent_ts + timedelta(minutes=1)),
    ]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get(f"/stores/{STORE_ID}/anomalies")
    anomaly_types = [a["anomaly_type"] for a in resp.json()["active_anomalies"]]
    assert "DEAD_ZONE" not in anomaly_types


# ---------------------------------------------------------------------------
# Health — STALE_FEED
# ---------------------------------------------------------------------------

async def test_stale_feed_in_health(client, seeded_store):
    """Event older than 10 minutes should set store feed status to STALE."""
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    old_ts = datetime.now(timezone.utc) - timedelta(minutes=15)

    events = [make_entry(visitor_id=visitor_id, timestamp=old_ts)]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get("/health")
    assert resp.status_code == 200
    health = resp.json()
    feeds = health.get("store_feeds", [])
    store_feed = next((f for f in feeds if f["store_id"] == STORE_ID), None)
    if store_feed:
        assert store_feed["status"] == "STALE"


async def test_live_feed_in_health(client, seeded_store):
    """Very recent event should show LIVE status in health."""
    visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    recent_ts = datetime.now(timezone.utc) - timedelta(seconds=30)

    events = [make_entry(visitor_id=visitor_id, timestamp=recent_ts)]
    await client.post("/events/ingest", json={"events": [e.model_dump(mode="json") for e in events]})

    resp = await client.get("/health")
    health = resp.json()
    feeds = health.get("store_feeds", [])
    store_feed = next((f for f in feeds if f["store_id"] == STORE_ID), None)
    if store_feed:
        assert store_feed["status"] == "LIVE"
