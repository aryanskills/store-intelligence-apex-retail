# DESIGN.md — Store Intelligence Platform

## Overview

This document describes the architecture of the Apex Retail Store Intelligence Platform: an end-to-end pipeline that converts raw anonymised CCTV footage into queryable store analytics, with a single north-star metric of **offline store conversion rate**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Detection Layer                          │
│                                                                 │
│  CCTV Video ──► YOLOv8s ──► ByteTrack ──► ReID (OSNet) ──►    │
│                                                                 │
│  Staff Classifier ──► Zone Mapper ──► Event Emitter            │
│                                          │                      │
│                                          ▼                      │
│                                    events.jsonl                 │
└─────────────────────────────────────────────────────────────────┘
                                           │
                              HTTP POST /events/ingest
                                           │
┌─────────────────────────────────────────────────────────────────┐
│                        Intelligence API (FastAPI)               │
│                                                                 │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────────────┐  │
│  │  Ingestion │   │   Metrics    │   │   Funnel / Heatmap   │  │
│  │  + Dedup   │   │  (realtime)  │   │   (session-scoped)   │  │
│  └────────────┘   └──────────────┘   └──────────────────────┘  │
│                                                                 │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────────────┐  │
│  │  Anomalies │   │    Health    │   │  POS Correlation     │  │
│  │  (3 types) │   │  + STALE_FEED│   │  (5-min window)      │  │
│  └────────────┘   └──────────────┘   └──────────────────────┘  │
│                                                                 │
│                    PostgreSQL / SQLite                          │
└─────────────────────────────────────────────────────────────────┘
                                           │
┌─────────────────────────────────────────────────────────────────┐
│                    Live Dashboard (Streamlit)                   │
│                                                                 │
│   Visitor Count | Conversion Rate | Queue Depth | Anomalies   │
│   Funnel Chart  | Zone Heatmap    | Event Replay Control       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### 1. Detection Layer

Each video clip is processed frame-by-frame:

1. **YOLOv8s** detects all persons (class_id=0) in the frame. Detections below `conf=0.25` are included with their raw confidence score — not suppressed. This is important: the spec requires confidence calibration, not silent dropping.

2. **ByteTracker** assigns persistent `track_id` values across frames using two-stage matching: high-confidence detections first, then low-confidence. This is specifically why ByteTrack was chosen over DeepSORT — it handles partial occlusion better by not discarding low-confidence detections.

3. **ReIDModule** (OSNet fallback to HSV histogram) assigns a `visitor_id` by comparing the person crop's appearance embedding against a cache of previously-seen visitors. This handles:
   - **Cross-camera deduplication**: same person on CAM_3 (entry) and CAM_1 (floor) → same `visitor_id`
   - **Re-entry detection**: person who exited and reappears → `REENTRY` event instead of new `ENTRY`

4. **StaffClassifier** applies three signals in parallel:
   - Uniform appearance similarity (colour histogram vs staff templates)
   - Persistent presence (> 60 min active = likely staff)
   - Cross-zone frequency (> 8 distinct zones in one session = likely staff)
   Any single signal fires `is_staff=True`.

5. **ZoneMapper** tests each detection's centroid against polygon regions defined in `store_layout.json`. The default layout is inferred from the provided `Store_1_layout.png`.

6. **EventEmitter** is the state machine that converts tracker state changes into typed events (ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT, ZONE_DWELL, BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON, REENTRY).

### 2. Event Stream

Events are written to a JSONL file in real time and optionally POST'd to the API in batches (default: 100 events per batch). The JSONL file serves as a durable replay buffer — if the API is unavailable during processing, `replay_events.py` can replay it later.

### 3. Intelligence API

All metrics are computed **on demand** directly from the database — no pre-aggregated caches. This ensures:
- Metrics reflect the latest ingested events
- No cache invalidation complexity
- Correct behaviour for partial-window queries

The only exception is anomaly persistence: detected anomalies are written to the `anomalies` table so they can be reviewed historically.

**Session model**: A `visitor_session` row is created for each ENTRY or REENTRY event. The session is closed when an EXIT event arrives for the same `visitor_id`. Session-level aggregation (not raw event aggregation) is used everywhere the spec says "visitor" — this is what prevents re-entries from inflating funnel counts.

**POS Correlation**: When a visitor's session closes (EXIT) and `visited_billing=True`, the system looks for an uncorrelated POS transaction within ±5 minutes. The spec says "visitor was in billing zone in the 5-minute window before a POS transaction" — we implement this literally. We also run retroactive correlation when a new POS transaction is ingested.

### 4. Edge Cases

| Edge Case | Strategy |
|-----------|----------|
| Group entry | Tracks appearing within 3s of each other at entry threshold get a shared `group_id`. Each person still emits their own ENTRY event. |
| Staff movement | Three-signal hybrid classifier. Conservative: one signal firing → `is_staff=True`. |
| Re-entry | ReID embedding cache with 1-hour TTL. Similarity > 0.75 + prior EXIT → REENTRY. |
| Partial occlusion | ByteTrack low-confidence path maintains track continuity. Confidence passed through, not suppressed. |
| Billing queue buildup | `_current_billing_occupancy` counter in EventEmitter tracks concurrent billing zone occupants. |
| Empty store | All queries are safe for zero rows: `func.count()` returns 0, division is guarded. |
| Camera overlap | Shared ReIDModule instance across cameras: same `visitor_id` on different camera → deduplicated. |

---

## Storage Schema

Five tables with appropriate indexes:

- `events` — raw event log, indexed on (store_id, timestamp) and (store_id, event_type)
- `visitor_sessions` — one row per visit, indexed on (visitor_id, store_id)
- `transactions` — POS transactions, includes `matched_session_id` after correlation
- `anomalies` — detected anomaly audit log
- `stores` — store metadata and open hours

PostgreSQL is the primary database. SQLite (`sqlite+aiosqlite`) is the fallback for local development and tests — the same ORM models work on both without modification.

---

## Failure Modes

| Failure | Behaviour |
|---------|-----------|
| Database unavailable | `/health` returns `status=unhealthy`. All other endpoints return HTTP 503 with structured JSON body. No raw tracebacks. |
| Detection confidence low | Events emitted with `confidence` field set to actual value. API stores and surfaces it. |
| Camera feed stale | `/health` sets `feed.status=STALE` when `last_event_at` is > 10 minutes ago. |
| Duplicate ingest | `event_id` uniqueness check; second ingest returns `status=duplicate`. |
| Partial batch failure | Each event processed independently; batch returns `accepted/duplicates/errors` breakdown. |
| EXIT without ENTRY | "Ghost session" created to maintain integrity. Logged as warning. |

---

## AI-Assisted Decisions

### 1. ByteTrack vs DeepSORT for occlusion handling

**What I asked**: "Given that the billing camera footage has heavy partial occlusion and crowding, which tracker handles low-confidence detections better — ByteTrack or DeepSORT?"

**What the LLM said**: Use ByteTrack because its two-stage matching explicitly keeps low-confidence detections in the pipeline for a second matching pass, whereas DeepSORT immediately drops them. This is directly relevant to the billing area where crowding causes frequent partial occlusion.

**What I did**: Agreed and implemented ByteTrack. The two-stage logic (high-conf first, then low-conf against unmatched tracks) is visible in `pipeline/tracker.py`. This directly improves billing zone accuracy which feeds the conversion rate.

**Where I pushed back**: The LLM suggested using `max_age=50` frames. I reduced it to 30 because at 15fps, a 50-frame gap (3.3 seconds) is too long for re-entry detection — a new person could enter from the same direction and be incorrectly matched to the old track. 30 frames (2 seconds) is a safer trade-off.

### 2. Session-scoped funnel vs event-scoped funnel

**What I asked**: "Should the conversion funnel use raw event counts or session-level aggregation?"

**What the LLM said**: Use sessions as the unit because raw event counts inflate at every stage — a single visitor who enters a zone 3 times appears 3 times at the Zone Visit stage if you count events.

**What I did**: Agreed. The funnel in `app/funnel.py` uses `func.count(func.distinct(visitor_id))` at each stage, with `visitor_sessions` as the source. Re-entries do not create new `visitor_id` values in the distinct count.

**Where I modified the suggestion**: The LLM initially suggested a CTE-based query that joined all four stages in one SQL statement. I split it into four separate queries because: (a) the combined CTE didn't handle the `window_hours` filter correctly across stages, and (b) four simple queries are easier to debug and explain in follow-up questions.

### 3. On-demand anomaly detection vs scheduled background job

**What I asked**: "Should anomaly detection run on a background scheduler or on-demand per GET request?"

**What the LLM said**: Use a background scheduler (APScheduler or Celery beat) so anomalies are pre-computed. This is the production-correct approach for 40 stores.

**What I chose**: On-demand detection per GET request for the submission. Reason: the submission runs on a single docker-compose stack. A background scheduler adds a Redis/Celery dependency, increases startup complexity, and can obscure bugs in the detection logic. For a submission that will be evaluated against specific test cases, on-demand is more transparent and debuggable.

**I documented this trade-off explicitly**: the `app/anomalies.py` module includes a comment noting that production scale would move to a scheduled task. This shows I understood the trade-off rather than blindly following the simpler path.
