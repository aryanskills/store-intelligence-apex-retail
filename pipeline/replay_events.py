"""
replay_events.py — replay a JSONL events file into the API.

Supports:
  - Batch replay (fast, for loading pre-processed events)
  - Simulated real-time replay (for Part E dashboard demo)

Usage:
  # Fast batch replay
  python pipeline/replay_events.py --file events.jsonl --api-url http://localhost:8000

  # Simulated real-time (replays at 10x video speed)
  python pipeline/replay_events.py --file events.jsonl --api-url http://localhost:8000 --realtime --speed 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

DEFAULT_BATCH_SIZE = 100
DEFAULT_API_URL = "http://localhost:8000"


def _normalise_event(raw: dict) -> dict:
    """
    Normalise events from the sample_events.jsonl format to our API schema.
    Handles the different field names in the provided sample data.
    """
    event_type_map = {
        "entry": "ENTRY",
        "exit": "EXIT",
        "zone_entered": "ZONE_ENTER",
        "zone_exited": "ZONE_EXIT",
        "queue_abandoned": "BILLING_QUEUE_ABANDON",
        "queue_completed": "BILLING_QUEUE_JOIN",
        # Already normalised
        "ENTRY": "ENTRY", "EXIT": "EXIT",
        "ZONE_ENTER": "ZONE_ENTER", "ZONE_EXIT": "ZONE_EXIT",
        "ZONE_DWELL": "ZONE_DWELL",
        "BILLING_QUEUE_JOIN": "BILLING_QUEUE_JOIN",
        "BILLING_QUEUE_ABANDON": "BILLING_QUEUE_ABANDON",
        "REENTRY": "REENTRY",
    }

    import uuid as _uuid

    event_type = event_type_map.get(
        raw.get("event_type", "ENTRY"), "ENTRY"
    )

    # visitor_id: try multiple field names
    visitor_id = (
        raw.get("visitor_id")
        or raw.get("id_token")
        or f"VIS_{raw.get('track_id', _uuid.uuid4().hex[:6])}"
    )
    if visitor_id and not visitor_id.startswith("VIS_"):
        visitor_id = f"VIS_{visitor_id}"

    # store_id
    store_id = (
        raw.get("store_id")
        or raw.get("store_code")
        or "STORE_BLR_002"
    )

    # timestamp
    ts = (
        raw.get("timestamp")
        or raw.get("event_timestamp")
        or raw.get("event_time")
        or raw.get("queue_join_ts")
        or datetime.now(timezone.utc).isoformat()
    )

    # zone_id
    zone_id = raw.get("zone_id") or raw.get("zone_name") or None

    normalised = {
        "event_id": raw.get("event_id") or str(_uuid.uuid4()),
        "store_id": store_id,
        "camera_id": raw.get("camera_id", "CAM_UNKNOWN"),
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": ts,
        "zone_id": zone_id,
        "dwell_ms": raw.get("dwell_ms", 0),
        "is_staff": raw.get("is_staff", False),
        "confidence": raw.get("confidence", 0.9),
        "metadata": {
            "queue_depth": raw.get("metadata", {}).get("queue_depth") if isinstance(raw.get("metadata"), dict) else None,
            "sku_zone": (
                raw.get("metadata", {}).get("sku_zone")
                if isinstance(raw.get("metadata"), dict)
                else raw.get("zone_name")
            ),
            "session_seq": (
                raw.get("metadata", {}).get("session_seq", 1)
                if isinstance(raw.get("metadata"), dict)
                else 1
            ),
            "group_id": raw.get("group_id"),
            "group_size": raw.get("group_size"),
            "gender_pred": raw.get("gender_pred") or raw.get("gender"),
            "age_bucket": raw.get("age_bucket"),
            "is_face_hidden": raw.get("is_face_hidden", False),
        },
    }

    # BILLING_QUEUE_JOIN requires queue_depth
    if normalised["event_type"] == "BILLING_QUEUE_JOIN":
        if normalised["metadata"]["queue_depth"] is None:
            normalised["metadata"]["queue_depth"] = 1

    return normalised


def replay_batch(
    events_file: str,
    api_url: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    store_id_override: Optional[str] = None,
) -> dict:
    """Load events from JSONL and POST them to the API in batches."""
    path = Path(events_file)
    if not path.exists():
        raise FileNotFoundError(f"Events file not found: {events_file}")

    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            normalised = _normalise_event(raw)
            if store_id_override:
                normalised["store_id"] = store_id_override
            events.append(normalised)

    print(f"Loaded {len(events)} events from {events_file}")

    total_accepted = total_dupes = total_errors = 0
    client = httpx.Client(base_url=api_url, timeout=30)

    for i in range(0, len(events), batch_size):
        batch = events[i : i + batch_size]
        try:
            resp = client.post("/events/ingest", json={"events": batch})
            resp.raise_for_status()
            data = resp.json()
            total_accepted += data["accepted"]
            total_dupes += data["duplicates"]
            total_errors += data["errors"]
            print(
                f"  Batch {i // batch_size + 1}: "
                f"accepted={data['accepted']} dupes={data['duplicates']} errors={data['errors']}"
            )
        except Exception as exc:
            print(f"  Batch {i // batch_size + 1} FAILED: {exc}")
            total_errors += len(batch)

    client.close()
    summary = {"accepted": total_accepted, "duplicates": total_dupes, "errors": total_errors}
    print(f"\nReplay complete: {summary}")
    return summary


def replay_realtime(
    events_file: str,
    api_url: str,
    speed: float = 1.0,
    store_id_override: Optional[str] = None,
) -> None:
    """
    Replay events in simulated real time, preserving inter-event gaps.
    Events are sent one by one (or in small batches per timestamp).
    """
    path = Path(events_file)
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            normalised = _normalise_event(raw)
            if store_id_override:
                normalised["store_id"] = store_id_override
            events.append(normalised)

    if not events:
        print("No events to replay.")
        return

    # Sort by timestamp
    def _ts(e):
        ts_str = e.get("timestamp", "")
        try:
            return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0

    events.sort(key=_ts)

    client = httpx.Client(base_url=api_url, timeout=10)
    first_event_ts = _ts(events[0])
    replay_start = time.time()
    total_sent = 0

    print(f"Starting real-time replay of {len(events)} events at {speed}x speed...")

    for evt in events:
        event_offset = (_ts(evt) - first_event_ts) / speed
        wall_offset = time.time() - replay_start
        sleep_time = event_offset - wall_offset
        if sleep_time > 0:
            time.sleep(sleep_time)

        try:
            resp = client.post("/events/ingest", json={"events": [evt]})
            if resp.status_code == 200:
                total_sent += 1
                ts_display = evt["timestamp"][:19]
                print(f"\r  Sent {total_sent}/{len(events)} | ts={ts_display}", end="", flush=True)
        except Exception as exc:
            print(f"\n  Error: {exc}")

    client.close()
    print(f"\nReal-time replay complete. {total_sent} events sent.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay events JSONL into the API")
    parser.add_argument("--file", required=True, help="Path to events JSONL file")
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--store-id", default=None, help="Override store_id in events")
    parser.add_argument("--realtime", action="store_true", help="Simulate real-time replay")
    parser.add_argument("--speed", type=float, default=10.0, help="Playback speed multiplier")
    args = parser.parse_args()

    if args.realtime:
        replay_realtime(
            events_file=args.file,
            api_url=args.api_url,
            speed=args.speed,
            store_id_override=args.store_id,
        )
    else:
        replay_batch(
            events_file=args.file,
            api_url=args.api_url,
            batch_size=args.batch_size,
            store_id_override=args.store_id,
        )


if __name__ == "__main__":
    main()
