"""
FastAPI application entrypoint.

Routes:
  POST /events/ingest
  POST /transactions/ingest   (load POS data)
  GET  /stores/{id}/metrics
  GET  /stores/{id}/funnel
  GET  /stores/{id}/heatmap
  GET  /stores/{id}/anomalies
  GET  /health

Production-aware:
  - Structured JSON logging on every request
  - DB 503 on connection failure (no raw tracebacks in responses)
  - Idempotent ingest (safe to replay)
  - Partial-success batch ingest
"""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.anomalies import get_anomalies
from app.database import AsyncSessionLocal, check_db_health, get_db, init_db
from app.funnel import get_funnel
from app.health import get_health
from app.heatmap import get_heatmap
from app.ingestion import ingest_events, ingest_transaction
from app.logging_config import configure_logging, get_logger, make_request_logger_middleware
from app.metrics import get_store_metrics
from app.models import (
    AnomalyResponse,
    FunnelResponse,
    HealthResponse,
    HeatmapResponse,
    IngestRequest,
    IngestResponse,
    StoreMetrics,
)

configure_logging()
logger = get_logger("app.main")


# ---------------------------------------------------------------------------
# Lifespan — DB init on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting store-intelligence API")
    await init_db()
    yield
    logger.info("Shutting down store-intelligence API")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Store Intelligence API",
    description="Apex Retail — offline store analytics platform",
    version="1.0.0",
    lifespan=lifespan,
)

# Attach structured logging middleware
app.middleware("http")(make_request_logger_middleware(app).dispatch)


# ---------------------------------------------------------------------------
# Global exception handlers — no raw tracebacks in responses
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception", extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": str(exc)},
    )


async def _check_db_or_503(db: AsyncSession) -> None:
    """Raise HTTP 503 if database is unreachable."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        ok = await check_db_health()
        if not ok:
            raise HTTPException(
                status_code=503,
                detail={"error": "database_unavailable", "message": "Database is not reachable."},
            )


# ---------------------------------------------------------------------------
# Event Ingestion
# ---------------------------------------------------------------------------

@app.post("/events/ingest", response_model=IngestResponse, status_code=200)
async def ingest_endpoint(
    request_body: IngestRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    """
    Ingest a batch of up to 500 events.
    Idempotent — duplicate event_ids are silently skipped.
    Partial success — malformed events return errors without failing the batch.
    """
    await _check_db_or_503(db)

    results = await ingest_events(request_body.events, db)

    accepted = sum(1 for r in results if r.status == "accepted")
    duplicates = sum(1 for r in results if r.status == "duplicate")
    errors = sum(1 for r in results if r.status == "error")

    # Expose event count via header for access log middleware
    response.headers["X-Event-Count"] = str(len(request_body.events))

    return IngestResponse(
        accepted=accepted,
        duplicates=duplicates,
        errors=errors,
        results=results,
    )


# ---------------------------------------------------------------------------
# POS Transaction Ingestion
# ---------------------------------------------------------------------------

@app.post("/transactions/ingest", status_code=200)
async def ingest_transactions_csv(
    file: UploadFile,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Upload a POS transactions CSV file.
    Expected columns: order_id, order_date, order_time, store_id, product_id, brand_name, total_amount
    """
    await _check_db_or_503(db)

    content = await file.read()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))

    inserted = 0
    skipped = 0
    errors_list = []

    for row in reader:
        try:
            # Parse timestamp from date + time columns
            date_str = row.get("order_date", "").strip()
            time_str = row.get("order_time", "").strip()

            # Handle DD-MM-YYYY format from sample data
            try:
                ts = datetime.strptime(f"{date_str} {time_str}", "%d-%m-%Y %H:%M:%S")
            except ValueError:
                ts = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")

            ts = ts.replace(tzinfo=timezone.utc)

            ok = await ingest_transaction(
                transaction_id=str(row["order_id"]),
                store_id=str(row["store_id"]).strip(),
                timestamp=ts,
                basket_value_inr=float(row.get("total_amount") or 0),
                db=db,
            )
            if ok:
                inserted += 1
            else:
                skipped += 1
        except Exception as exc:
            errors_list.append({"row": dict(row), "error": str(exc)})

    return {"inserted": inserted, "skipped": skipped, "errors": len(errors_list)}


# ---------------------------------------------------------------------------
# Store Metrics
# ---------------------------------------------------------------------------

@app.get("/stores/{store_id}/metrics", response_model=StoreMetrics)
async def metrics_endpoint(
    store_id: str,
    window_hours: int = Query(default=24, ge=1, le=168),
    db: AsyncSession = Depends(get_db),
) -> StoreMetrics:
    await _check_db_or_503(db)
    return await get_store_metrics(store_id=store_id, db=db, window_hours=window_hours)


# ---------------------------------------------------------------------------
# Conversion Funnel
# ---------------------------------------------------------------------------

@app.get("/stores/{store_id}/funnel", response_model=FunnelResponse)
async def funnel_endpoint(
    store_id: str,
    window_hours: int = Query(default=24, ge=1, le=168),
    db: AsyncSession = Depends(get_db),
) -> FunnelResponse:
    await _check_db_or_503(db)
    return await get_funnel(store_id=store_id, db=db, window_hours=window_hours)


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse)
async def heatmap_endpoint(
    store_id: str,
    window_hours: int = Query(default=24, ge=1, le=168),
    db: AsyncSession = Depends(get_db),
) -> HeatmapResponse:
    await _check_db_or_503(db)
    return await get_heatmap(store_id=store_id, db=db, window_hours=window_hours)


# ---------------------------------------------------------------------------
# Anomalies
# ---------------------------------------------------------------------------

@app.get("/stores/{store_id}/anomalies", response_model=AnomalyResponse)
async def anomalies_endpoint(
    store_id: str,
    db: AsyncSession = Depends(get_db),
) -> AnomalyResponse:
    await _check_db_or_503(db)
    return await get_anomalies(store_id=store_id, db=db)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_endpoint(
    db: AsyncSession = Depends(get_db),
) -> HealthResponse:
    # Health endpoint must not 503 even if DB is down — it's the canary
    try:
        return await get_health(db=db)
    except Exception as exc:
        logger.warning("Health check degraded", extra={"error": str(exc)})
        return HealthResponse(
            status="unhealthy",
            database="disconnected",
            checked_at=datetime.now(timezone.utc),
            store_feeds=[],
        )
