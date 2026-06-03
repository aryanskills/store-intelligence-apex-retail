"""
Structured JSON logging configuration.
Every request emits: trace_id, store_id, endpoint, latency_ms, status_code, event_count.
Uses Python's standard logging with python-json-logger for JSON formatting.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Callable

from pythonjsonlogger import jsonlogger

# ContextVar allows per-request trace context without thread-local hacks
_trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")
_store_id_var: ContextVar[str] = ContextVar("store_id", default="")


def get_trace_id() -> str:
    return _trace_id_var.get()


def set_trace_id(tid: str) -> None:
    _trace_id_var.set(tid)


def get_store_id() -> str:
    return _store_id_var.get()


def set_store_id(sid: str) -> None:
    _store_id_var.set(sid)


class ContextFilter(logging.Filter):
    """Injects trace_id and store_id from context into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = get_trace_id()
        record.store_id = get_store_id()
        return True


def configure_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()

    formatter = jsonlogger.JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        rename_fields={"asctime": "timestamp", "levelname": "level"},
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(ContextFilter())

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)

    # Silence noisy libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# FastAPI middleware helpers
# ---------------------------------------------------------------------------

def make_request_logger_middleware(app: "FastAPI") -> Callable:  # type: ignore[name-defined]
    """
    Returns an ASGI middleware that:
    - Assigns a trace_id per request
    - Logs structured request/response info including latency_ms
    """
    import json

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import Response

    logger = get_logger("api.access")

    class RequestLoggerMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Callable) -> Response:
            trace_id = request.headers.get("X-Trace-Id", str(uuid.uuid4()))
            set_trace_id(trace_id)

            # Try to extract store_id from path
            path = request.url.path
            store_id = ""
            parts = path.split("/")
            if "stores" in parts:
                idx = parts.index("stores")
                if idx + 1 < len(parts):
                    store_id = parts[idx + 1]
            set_store_id(store_id)

            start = time.perf_counter()
            response = await call_next(request)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            # event_count is set by ingest endpoint via response header
            event_count = int(response.headers.get("X-Event-Count", 0))

            logger.info(
                "request",
                extra={
                    "trace_id": trace_id,
                    "store_id": store_id,
                    "endpoint": f"{request.method} {path}",
                    "latency_ms": latency_ms,
                    "status_code": response.status_code,
                    "event_count": event_count,
                },
            )
            response.headers["X-Trace-Id"] = trace_id
            return response

    return RequestLoggerMiddleware(app)
