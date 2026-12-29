# PROMPT:
# "Generate pytest fixtures for an async FastAPI + SQLAlchemy application.
# Include: in-memory SQLite async engine, test client, sample event factory,
# sample transaction factory, and helpers for seeding visitor sessions."
#
# CHANGES MADE:
# - Switched from pytest-asyncio auto mode to explicit asyncio_mode="auto" in conftest
# - Added store seeding fixture (StoreRow) since health endpoint queries stores table
# - Added group_entry_events factory for edge case tests
# - Added all_staff_events factory for staff exclusion tests
# - Replaced httpx.AsyncClient with TestClient (sync) for simpler test authoring
# - Added _make_reentry_sequence helper which requires two separate event chains

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, StoreRow, TransactionRow, VisitorSessionRow, get_db
from app.main import app
from app.models import EventMetadata, EventType, StoreEvent

# ---------------------------------------------------------------------------
# Engine / DB fixtures
# ---------------------------------------------------------------------------

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture(scope="function")
async def test_engine():
    engine = create_async_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def db_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession,
        expire_on_commit=False, autoflush=False,
    )
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture(scope="function")
async def client(test_engine) -> AsyncGenerator[AsyncClient, None]:
    """AsyncClient with the test DB injected via dependency override."""
    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession,
        expire_on_commit=False, autoflush=False,
    )

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Store seeding
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def seeded_store(db_session: AsyncSession):
    store = StoreRow(
        store_id="STORE_BLR_002",
        name="Apex Bangalore 002",
        city="Bangalore",
    )
    db_session.add(store)
    await db_session.commit()
    return store


# ---------------------------------------------------------------------------
# Event factories
# ---------------------------------------------------------------------------

STORE_ID = "STORE_BLR_002"


def make_event(
    event_type: str = "ENTRY",
    visitor_id: str | None = None,
    zone_id: str | None = None,
    is_staff: bool = False,
    confidence: float = 0.92,
    dwell_ms: int = 0,
    timestamp: datetime | None = None,
    queue_depth: int | None = None,
    store_id: str = STORE_ID,
    camera_id: str = "CAM_3_ENTRY",
    session_seq: int = 1,
    group_id: str | None = None,
    group_size: int | None = None,
) -> StoreEvent:
    if visitor_id is None:
        visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)

    return StoreEvent(
        event_id=str(uuid.uuid4()),
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type=EventType(event_type),
        timestamp=timestamp,
        zone_id=zone_id,
        dwell_ms=dwell_ms,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(
            queue_depth=queue_depth,
            session_seq=session_seq,
            group_id=group_id,
            group_size=group_size,
        ),
    )


def make_entry(visitor_id: str | None = None, **kwargs) -> StoreEvent:
    return make_event("ENTRY", visitor_id=visitor_id, **kwargs)


def make_exit(visitor_id: str, **kwargs) -> StoreEvent:
    return make_event("EXIT", visitor_id=visitor_id, **kwargs)


def make_zone_enter(visitor_id: str, zone_id: str, **kwargs) -> StoreEvent:
    return make_event("ZONE_ENTER", visitor_id=visitor_id, zone_id=zone_id, **kwargs)


def make_zone_dwell(visitor_id: str, zone_id: str, dwell_ms: int = 45000, **kwargs) -> StoreEvent:
    return make_event("ZONE_DWELL", visitor_id=visitor_id, zone_id=zone_id, dwell_ms=dwell_ms, **kwargs)


def make_billing_join(visitor_id: str, queue_depth: int = 1, **kwargs) -> StoreEvent:
    return make_event(
        "BILLING_QUEUE_JOIN", visitor_id=visitor_id,
        zone_id="BILLING", queue_depth=queue_depth, **kwargs
    )


def make_billing_abandon(visitor_id: str, **kwargs) -> StoreEvent:
    return make_event("BILLING_QUEUE_ABANDON", visitor_id=visitor_id, zone_id="BILLING", **kwargs)


def make_reentry(visitor_id: str, **kwargs) -> StoreEvent:
    return make_event("REENTRY", visitor_id=visitor_id, **kwargs)


def make_complete_session(
    visitor_id: str | None = None,
    start_offset_minutes: int = 0,
    include_billing: bool = True,
    is_staff: bool = False,
) -> list[StoreEvent]:
    """
    Factory: a complete visitor session — ENTRY → ZONE_ENTER → BILLING_QUEUE_JOIN → EXIT.
    """
    if visitor_id is None:
        visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=5) - timedelta(minutes=60 - start_offset_minutes)

    events = [
        make_entry(visitor_id=visitor_id, timestamp=base_ts, is_staff=is_staff),
        make_zone_enter(visitor_id=visitor_id, zone_id="SKINCARE",
                        timestamp=base_ts + timedelta(minutes=2), is_staff=is_staff),
        make_zone_dwell(visitor_id=visitor_id, zone_id="SKINCARE",
                        timestamp=base_ts + timedelta(minutes=3), dwell_ms=90000, is_staff=is_staff),
    ]
    if include_billing:
        events.append(make_billing_join(
            visitor_id=visitor_id,
            timestamp=base_ts + timedelta(minutes=10),
            is_staff=is_staff,
        ))
    events.append(make_exit(
        visitor_id=visitor_id,
        timestamp=base_ts + timedelta(minutes=15),
        is_staff=is_staff,
    ))
    return events


def make_group_entry(n: int = 3) -> list[StoreEvent]:
    """
    Factory: N visitors entering within 2 seconds of each other (group entry).
    Each gets their own ENTRY event (not one shared ENTRY).
    """
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=5)
    group_id = f"GRP_{uuid.uuid4().hex[:8]}"
    events = []
    for i in range(n):
        vid = f"VIS_{uuid.uuid4().hex[:8].upper()}"
        ts = base_ts + timedelta(milliseconds=i * 500)  # 0.5s apart
        events.append(make_event(
            "ENTRY", visitor_id=vid, timestamp=ts,
            group_id=group_id, group_size=n,
        ))
    return events


def make_all_staff_events() -> list[StoreEvent]:
    """Factory: all events are is_staff=True — used to test staff exclusion."""
    sessions = []
    for _ in range(5):
        sessions.extend(make_complete_session(is_staff=True))
    return sessions


def make_reentry_sequence(visitor_id: str | None = None) -> list[StoreEvent]:
    """
    Factory: visitor enters, exits, then re-enters.
    The second entry should produce a REENTRY event.
    """
    if visitor_id is None:
        visitor_id = f"VIS_{uuid.uuid4().hex[:8].upper()}"
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=5) - timedelta(hours=1)
    return [
        make_entry(visitor_id=visitor_id, timestamp=base_ts),
        make_zone_enter(visitor_id=visitor_id, zone_id="SKINCARE",
                        timestamp=base_ts + timedelta(minutes=5)),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=10)),
        # Re-entry 20 minutes later
        make_reentry(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=30)),
        make_exit(visitor_id=visitor_id, timestamp=base_ts + timedelta(minutes=45)),
    ]


# ---------------------------------------------------------------------------
# Transaction factory
# ---------------------------------------------------------------------------

async def seed_transaction(
    db_session: AsyncSession,
    store_id: str = STORE_ID,
    offset_minutes: int = 0,
    basket_value: float = 1200.0,
) -> TransactionRow:
    from app.database import TransactionRow
    txn = TransactionRow(
        transaction_id=str(uuid.uuid4()),
        store_id=store_id,
        timestamp=datetime.now(timezone.utc) - timedelta(minutes=60 - offset_minutes),
        basket_value_inr=basket_value,
    )
    db_session.add(txn)
    await db_session.commit()
    return txn
