"""
Database layer: async SQLAlchemy engine, session factory, and ORM table definitions.

Supports both PostgreSQL (production) and SQLite (dev/test fallback).
Connection string is read from DATABASE_URL env var.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite+aiosqlite:///./store_intelligence.db",
)

# SQLite needs check_same_thread=False; Postgres doesn't need it
connect_args: dict = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    connect_args=connect_args,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


# ---------------------------------------------------------------------------
# ORM Base + Tables
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class EventRow(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(36), nullable=False, unique=True, index=True)
    store_id = Column(String(64), nullable=False, index=True)
    camera_id = Column(String(64), nullable=False)
    visitor_id = Column(String(64), nullable=False, index=True)
    event_type = Column(String(32), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    zone_id = Column(String(64), nullable=True)
    dwell_ms = Column(Integer, default=0)
    is_staff = Column(Boolean, default=False, index=True)
    confidence = Column(Float, default=1.0)
    # JSON-serialized metadata
    meta_queue_depth = Column(Integer, nullable=True)
    meta_sku_zone = Column(String(64), nullable=True)
    meta_session_seq = Column(Integer, default=1)
    meta_group_id = Column(String(64), nullable=True)
    meta_group_size = Column(Integer, nullable=True)
    meta_gender_pred = Column(String(8), nullable=True)
    meta_age_bucket = Column(String(16), nullable=True)
    meta_reentry_gap_seconds = Column(Float, nullable=True)
    ingested_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        Index("ix_events_store_ts", "store_id", "timestamp"),
        Index("ix_events_store_type", "store_id", "event_type"),
        Index("ix_events_visitor_store", "visitor_id", "store_id"),
    )


class VisitorSessionRow(Base):
    """
    One row per visitor per visit window.
    Re-entries create a new row with reentry=True.
    """
    __tablename__ = "visitor_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), nullable=False, unique=True, index=True)
    store_id = Column(String(64), nullable=False, index=True)
    visitor_id = Column(String(64), nullable=False, index=True)
    entry_at = Column(DateTime(timezone=True), nullable=False)
    exit_at = Column(DateTime(timezone=True), nullable=True)
    is_staff = Column(Boolean, default=False, index=True)
    is_reentry = Column(Boolean, default=False)
    visited_billing = Column(Boolean, default=False)
    converted = Column(Boolean, default=False)
    total_dwell_ms = Column(Integer, default=0)
    zone_sequence = Column(Text, nullable=True)   # comma-separated zone_ids
    group_id = Column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_sessions_store_entry", "store_id", "entry_at"),
        Index("ix_sessions_visitor", "visitor_id", "store_id"),
    )


class TransactionRow(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), nullable=False, unique=True, index=True)
    store_id = Column(String(64), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    basket_value_inr = Column(Float, nullable=True)
    matched_visitor_id = Column(String(64), nullable=True)   # set after correlation
    matched_session_id = Column(String(36), nullable=True)


class AnomalyRow(Base):
    __tablename__ = "anomalies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    anomaly_id = Column(String(36), nullable=False, unique=True, index=True)
    store_id = Column(String(64), nullable=False, index=True)
    anomaly_type = Column(String(32), nullable=False)
    severity = Column(String(16), nullable=False)
    detected_at = Column(DateTime(timezone=True), nullable=False, index=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    description = Column(Text)
    suggested_action = Column(Text)
    extra_json = Column(Text, nullable=True)   # JSON blob for extra metadata


class StoreRow(Base):
    __tablename__ = "stores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    store_id = Column(String(64), nullable=False, unique=True, index=True)
    name = Column(String(256), nullable=True)
    city = Column(String(64), nullable=True)
    timezone = Column(String(64), default="Asia/Kolkata")
    open_hour = Column(Integer, default=10)
    close_hour = Column(Integer, default=22)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Session dependency for FastAPI
# ---------------------------------------------------------------------------

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Create all tables if they don't exist (used in dev/test without Alembic)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def check_db_health() -> bool:
    """Ping the database. Returns True if reachable."""
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
