# Store Intelligence Platform

**Apex Retail — Offline Store Analytics | End-to-End CCTV → API Pipeline**

---

## Quick Start (5 commands)

🚀 Live API: https://store-intelligence-apex-retail-1.onrender.com

📖 Swagger Docs: https://store-intelligence-apex-retail-1.onrender.com/docs

📄 OpenAPI JSON: https://store-intelligence-apex-retail-1.onrender.com/openapi.json

📊 Live Dashboard: https://store-intelligence-dashboard-dupr.onrender.com

❤️ Health Check: https://store-intelligence-apex-retail-1.onrender.com/health

```bash
# 1. Clone and enter repo
git clone <your-repo-url> store-intelligence && cd store-intelligence

# 2. Copy your video clips and POS data into sample_data/
cp /path/to/your/clips/*.mp4 sample_data/
cp /path/to/POS_transactions.csv sample_data/

# 3. Start the API + database
docker compose up -d

# 4. Run the detection pipeline against all clips
bash pipeline/run.sh sample_data/ http://localhost:8000 STORE_BLR_002

# 5. Open the dashboard
open http://localhost:8501
```
### Note on Render Free Tier

The deployed services run on Render's free tier. If inactive for a period, the API may take 30–60 seconds to wake up on the first request. After wake-up, the dashboard and API operate normally.

That's it. The API is live at `http://localhost:8000` and the dashboard at `http://localhost:8501`.

---

## Architecture Overview

```
CCTV Clips ──► YOLOv8s ──► ByteTrack ──► ReID (OSNet) ──► Events JSONL
                                                                │
                                          POST /events/ingest ◄┘
                                                │
                                        FastAPI + PostgreSQL
                                                │
                              ┌─────────────────┼─────────────────┐
                              ▼                 ▼                  ▼
                        /metrics           /funnel            /anomalies
                   (conversion rate)  (4-stage funnel)   (queue/drop/dead)
                              │
                        Streamlit Dashboard
```

See [DESIGN.md](DESIGN.md) for full architecture and data flow.

---

## Services

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI intelligence API |
| Dashboard | 8501 | Streamlit live dashboard |
| PostgreSQL | 5432 | Primary database |

---

## API Endpoints

### `POST /events/ingest`
Ingest up to 500 events. Idempotent by `event_id`. Returns per-event status.

```bash
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d '{"events": [{"event_id": "...", "store_id": "STORE_BLR_002", ...}]}'
```

### `GET /stores/{store_id}/metrics`
Real-time store metrics — visitors, conversion rate, dwell, queue depth.

```bash
curl http://localhost:8000/stores/STORE_BLR_002/metrics
# → {"unique_visitors": 42, "conversion_rate": 0.31, ...}
```

### `GET /stores/{store_id}/funnel`
4-stage conversion funnel: Entry → Zone Visit → Billing Queue → Purchase.

```bash
curl http://localhost:8000/stores/STORE_BLR_002/funnel
```

### `GET /stores/{store_id}/heatmap`
Zone visit frequency + dwell, normalised 0–100. Includes `data_confidence` flag.

```bash
curl http://localhost:8000/stores/STORE_BLR_002/heatmap
```

### `GET /stores/{store_id}/anomalies`
Active anomalies: QUEUE_SPIKE, CONVERSION_DROP, DEAD_ZONE. Includes severity + suggested_action.

```bash
curl http://localhost:8000/stores/STORE_BLR_002/anomalies
```

### `GET /health`
Service health, database status, per-store feed status with STALE_FEED warning.

```bash
curl http://localhost:8000/health
```

### `POST /transactions/ingest`
Upload POS transactions CSV.

```bash
curl -X POST http://localhost:8000/transactions/ingest \
  -F "file=@sample_data/POS_transactions.csv"
```

---

## Detection Pipeline

### Process a single camera

```bash
python pipeline/detect.py \
  --video sample_data/CAM_3_entry.mp4 \
  --camera-id CAM_3_ENTRY \
  --store-id STORE_BLR_002 \
  --output output_events/events.jsonl \
  --api-url http://localhost:8000
```

### Process all cameras (recommended)

```bash
bash pipeline/run.sh sample_data/ http://localhost:8000 STORE_BLR_002
```

**Camera processing order:**
1. Entry camera (CAM_3) — establishes ENTRY/EXIT events
2. Zone cameras (CAM_1, CAM_2) — establishes ZONE events
3. Billing camera (CAM_5) — establishes BILLING_QUEUE events

Cross-camera deduplication is handled automatically via the shared ReIDModule.

### Options

```
--device cpu|cuda|mps     Inference device (default: cpu)
--skip-frames N           Process 1 of every N frames (default: 2 = 7.5fps)
--start-time ISO8601      Real-world datetime of clip start frame
--layout path/to/store_layout.json
```

---

## Event Replay (for dashboard demo)

### Batch replay (fast)
```bash
python pipeline/replay_events.py \
  --file output_events/STORE_BLR_002_events.jsonl \
  --api-url http://localhost:8000
```

### Simulated real-time replay (for live dashboard)
```bash
python pipeline/replay_events.py \
  --file output_events/STORE_BLR_002_events.jsonl \
  --api-url http://localhost:8000 \
  --realtime \
  --speed 10
```

The dashboard auto-refreshes every 5 seconds. With `--speed 10`, a 20-minute clip replays in 2 minutes while the dashboard shows live metric updates.

---

## Running Tests

### Install test dependencies
```bash
pip install fastapi uvicorn sqlalchemy[asyncio] aiosqlite pydantic httpx \
            pytest pytest-asyncio pytest-cov python-json-logger pythonjsonlogger
```

### Run tests
```bash
pytest tests/ -v
```

### Run with coverage
```bash
pytest tests/ --cov=app --cov-report=term-missing
```

### Expected coverage breakdown
| Module | Coverage |
|--------|----------|
| app/models.py | ~95% |
| app/ingestion.py | ~85% |
| app/metrics.py | ~90% |
| app/funnel.py | ~90% |
| app/anomalies.py | ~80% |
| app/health.py | ~80% |

---

## Sample Output

### `/stores/STORE_BLR_002/metrics`
```json
{
  "store_id": "STORE_BLR_002",
  "window_start": "2026-03-03T00:00:00Z",
  "window_end": "2026-03-03T23:59:59Z",
  "unique_visitors": 47,
  "converted_visitors": 15,
  "conversion_rate": 0.319,
  "avg_dwell_ms": 487000,
  "zone_dwell": [
    {"zone_id": "SKINCARE", "avg_dwell_ms": 92000, "visit_count": 34},
    {"zone_id": "MAKEUP", "avg_dwell_ms": 76000, "visit_count": 28}
  ],
  "current_queue_depth": 2,
  "abandonment_rate": 0.08,
  "staff_excluded_count": 3
}
```

### `/stores/STORE_BLR_002/funnel`
```json
{
  "store_id": "STORE_BLR_002",
  "stages": [
    {"stage": "Entry",         "count": 47, "drop_off_pct": 0.0},
    {"stage": "Zone Visit",    "count": 38, "drop_off_pct": 19.1},
    {"stage": "Billing Queue", "count": 19, "drop_off_pct": 50.0},
    {"stage": "Purchase",      "count": 15, "drop_off_pct": 21.0}
  ]
}
```

### `/stores/STORE_BLR_002/anomalies`
```json
{
  "active_anomalies": [
    {
      "anomaly_type": "QUEUE_SPIKE",
      "severity": "WARN",
      "description": "Billing queue depth is 6 in the last 5 minutes.",
      "suggested_action": "Monitor billing counter — queue building."
    }
  ]
}
```

---

## Development Setup (without Docker)

```bash
# API
pip install -r requirements.api.txt
export DATABASE_URL=sqlite+aiosqlite:///./dev.db
export DATABASE_URL_SYNC=sqlite:///./dev.db
uvicorn app.main:app --reload

# Dashboard (separate terminal)
pip install -r requirements.dashboard.txt
export API_BASE_URL=http://localhost:8000
streamlit run dashboard/streamlit_app.py

# Pipeline (separate terminal)
pip install -r requirements.pipeline.txt
python pipeline/detect.py --video sample_data/CAM_3_entry.mp4 \
  --camera-id CAM_3_ENTRY --store-id STORE_BLR_002 \
  --output events.jsonl --api-url http://localhost:8000
```

---

## Repository Structure

```
store-intelligence/
├── docker-compose.yml          # API + DB + Dashboard
├── Dockerfile.api              # API container
├── Dockerfile.dashboard        # Dashboard container
├── requirements.api.txt
├── requirements.pipeline.txt
├── requirements.dashboard.txt
│
├── pipeline/
│   ├── detect.py               # YOLOv8s + ByteTrack main pipeline
│   ├── tracker.py              # ByteTrack implementation
│   ├── reid.py                 # OSNet / HSV ReID module
│   ├── zones.py                # Zone polygon mapper
│   ├── staff_classifier.py     # Hybrid staff detection
│   ├── event_emitter.py        # State machine → events
│   ├── replay_events.py        # Batch / real-time event replay
│   └── run.sh                  # One-command all-camera processing
│
├── app/
│   ├── main.py                 # FastAPI routes
│   ├── models.py               # Pydantic V2 schemas
│   ├── database.py             # SQLAlchemy ORM + session
│   ├── ingestion.py            # Ingest + session state machine
│   ├── metrics.py              # Real-time metrics
│   ├── funnel.py               # Conversion funnel
│   ├── heatmap.py              # Zone heatmap
│   ├── anomalies.py            # Anomaly detection
│   ├── health.py               # Health + STALE_FEED
│   └── logging_config.py       # Structured JSON logging
│
├── dashboard/
│   └── streamlit_app.py        # Live metrics dashboard
│
├── tests/
│   ├── conftest.py             # Fixtures + factories
│   ├── test_ingest.py          # Ingestion tests
│   ├── test_metrics.py         # Metrics tests
│   ├── test_funnel.py          # Funnel tests
│   ├── test_anomalies.py       # Anomaly tests
│   └── test_reentry.py         # Re-entry edge case tests
│
├── alembic/                    # Database migrations
├── sample_data/                # Place video clips here
├── README.md
├── DESIGN.md
└── CHOICES.md
```

---

## North Star Metric

```
Conversion Rate = Visitors who completed a purchase ÷ Total unique visitors

Every component improves this metric:
  - Detection accuracy       → correct visitor count (denominator)
  - POS correlation          → correct purchase attribution (numerator)
  - Re-entry handling        → prevents denominator inflation
  - Staff exclusion          → prevents denominator inflation
  - Funnel endpoint          → shows where the numerator is lost
  - Anomaly detection        → alerts when the metric is degrading
```

---

## Decisions Summary

```
See [CHOICES.md](CHOICES.md) for full reasoning. In brief:

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Detection model | YOLOv8s | Best accuracy/speed trade-off on CPU for 15fps retail CCTV |
| Tracker | ByteTrack | Two-stage matching handles partial occlusion better than DeepSORT |
| ReID | OSNet (HSV fallback) | Strong appearance features; CPU-deployable fallback available |
| Database | PostgreSQL + SQLite fallback | Same ORM models work on both |
| API style | On-demand SQL | Correct for test harness; documented production evolution path |
```
---

## Screenshots



### Dashboard

![Dashboard](screenshots/dashboard.png)

### Swagger Documentation

![Swagger](screenshots/swagger.png)

### Render Deployment

![Render](screenshots/render-live.png)


---


