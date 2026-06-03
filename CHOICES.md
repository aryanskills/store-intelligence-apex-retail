# CHOICES.md — Three Key Design Decisions

Each decision is documented with: options considered, what AI suggested, what was chosen, and why.

---

## Decision 1 — Detection Model: YOLOv8s

### Options Considered

| Model | Speed | Accuracy | Occlusion | Notes |
|-------|-------|----------|-----------|-------|
| YOLOv8n (nano) | Fastest | Lower mAP | Poor | Too inaccurate for billing occlusion |
| **YOLOv8s (small)** | Fast | Good mAP | Acceptable | Selected |
| YOLOv8m (medium) | Moderate | Better mAP | Better | Too slow for 15fps real-time |
| YOLOv9 | Moderate | Better than v8 | Good | Newer, less ecosystem support |
| RT-DETR | Moderate | Transformer-based | Good | GPU-dependent; CPU performance poor |
| MediaPipe | Fast | Pose-focused | Limited | Not ideal for crowd counting |

### What AI Suggested

When I asked Claude: *"For a retail CCTV scenario at 15fps, 1080p, with partial occlusion in a billing queue, which YOLO variant has the best accuracy-to-latency trade-off on CPU?"*

The recommendation was YOLOv8s. The reasoning: YOLOv8n is designed for edge devices and loses significant mAP compared to YOLOv8s on crowded scenes. YOLOv8m gives marginal improvement in the retail crowd density range (typically 1-10 people per frame) but at 40-50% higher latency. YOLOv8s hits the 15fps real-time threshold on a modern CPU while retaining enough accuracy for the challenge evaluation metrics.

### What Was Chosen and Why

**YOLOv8s** — agreed with the suggestion for these additional reasons:

1. **Confidence calibration matters more than peak mAP here.** The spec says "do not suppress low-confidence events." YOLOv8s at `conf=0.25` gives useful low-confidence detections that ByteTrack can still match to tracks. YOLOv8n at the same threshold generates more false positives per low-conf detection.

2. **Ultralytics ecosystem is well-documented.** If asked follow-up questions about the detection pipeline, I can cite papers, community benchmarks, and my own observations. RT-DETR is harder to defend without a GPU.

3. **Staff detection benefit.** The `--skip-frames 2` setting processes every 2nd frame at 7.5fps effective rate, which is enough for dwell tracking and well within YOLOv8s throughput.

### Where I Disagreed with AI

AI suggested using `conf=0.4` as the minimum threshold to reduce false positives. I rejected this. The spec explicitly penalises "silently dropped" low-confidence events. Setting `conf=0.25` and passing the confidence value through to the event schema is the correct approach — let the API consumer decide what to do with low-confidence events.

---

## Decision 2 — Event Schema Design

### Options Considered

**Option A — Minimal flat schema**: Only the fields required by the spec. No metadata nesting.
```json
{"event_id": "...", "event_type": "ENTRY", "visitor_id": "...", "timestamp": "..."}
```

**Option B — Spec-exact schema**: Exactly what the spec prescribes, including the `metadata` object.

**Option C — Extended schema (chosen)**: Spec schema plus additional fields in metadata for group tracking, gender/age predictions, camera transitions, and reentry gap.

### What AI Suggested

When I asked: *"How should I handle group entry metadata in the event schema without breaking the spec's required schema?"*

AI suggested putting group information in the `metadata` object (which the spec says supports arbitrary additional fields via `"extra": "allow"` in Pydantic). Specifically: `group_id` and `group_size` in metadata, so the base event schema stays spec-compliant while group context is preserved.

### What Was Chosen and Why

**Option C** — extended spec-compliant schema. Key decisions:

1. **`group_id` and `group_size` in metadata**: Enables the API to correlate group members and verify that group entry produces N ENTRY events (not 1). This is directly tested in `test_ingest.py::test_group_entry_counts_individuals`.

2. **`reentry_gap_seconds` in metadata**: When a REENTRY event fires, this field records how long the visitor was outside the store. This is useful for distinguishing "stepped out briefly" from "came back hours later" — different business interpretations.

3. **`camera_transition` in metadata**: When cross-camera deduplication merges a track, this records which camera transition was resolved (e.g. `"CAM_ENTRY_01->CAM_FLOOR_01"`). Useful for auditing deduplication quality.

4. **Pydantic V2 `model_validator`**: Rather than just field-level validation, I added a model-level validator that enforces `zone_id` is present for all zone events and `queue_depth` is non-null for `BILLING_QUEUE_JOIN`. This catches schema misuse at the API boundary, not silently in the database.

### Where I Disagreed with AI

AI suggested making `zone_id` optional even for `BILLING_QUEUE_JOIN`. I rejected this: a BILLING_QUEUE_JOIN without a `zone_id` is operationally meaningless — you cannot compute dead zone anomalies or heatmaps without knowing which zone it was. Making it required with a validation error is the correct choice.

---

## Decision 3 — API Architecture: On-demand Computation vs Materialised Views

### Options Considered

**Option A — Materialised views / pre-aggregation**: Run a background job every N minutes that computes metrics and writes them to a summary table. API reads from summary table.

**Option B — On-demand SQL computation (chosen)**: Every GET request runs SQL aggregations directly against the events and sessions tables.

**Option C — Redis cache with TTL**: Compute on first request, cache result in Redis for 30 seconds.

### What AI Suggested

When I asked: *"For /stores/{id}/metrics serving 40 stores in real time, which approach handles scale better?"*

AI recommended a hybrid: materialised views for the 7-day historical metrics (used in anomaly detection's conversion drop comparison), and on-demand computation for the real-time window (last 24h). Redis cache for a 30-second TTL to absorb request spikes.

### What Was Chosen and Why

**Option B — On-demand for the submission**, with the following reasoning:

1. **Test correctness requires immediacy.** The scoring harness ingests events then immediately queries `/metrics`. A 30-second cache or a 5-minute materialisation job would cause tests to fail because the freshly ingested events would not appear in the metrics response.

2. **The submission runs a single-node docker-compose stack.** Redis adds a third service dependency. For the submission window, simplicity scores higher than scalability architecture.

3. **The queries are correct by construction.** On-demand queries always reflect the latest state. With pre-aggregation, you need invalidation logic — and invalidation bugs are harder to test and explain.

### Where I Agreed with the AI's Production Concern

The AI was right that at 40 live stores at real throughput, on-demand `COUNT(DISTINCT visitor_id)` across a 24-hour events table with millions of rows will degrade. The correct production evolution is:

- Add a `session_summary` materialised view (or a daily aggregate table updated by a background job)
- Keep on-demand for sub-minute windows (real-time queue depth, current visitors)
- Use the materialised summary for historical comparisons (anomaly detection's 7-day baseline)

I documented this in `DESIGN.md` under the anomaly detection section. I would explain this exactly in a follow-up question about scaling the `/funnel` endpoint to 40 stores.

---

## Summary Table

| Decision | AI Suggested | Chose | Reason for Deviation |
|----------|-------------|-------|---------------------|
| Detection model | YOLOv8s, conf=0.4 | YOLOv8s, conf=0.25 | Spec: do not suppress low-conf events |
| Schema for groups | metadata fields | metadata fields + validated | Added model-level validators for zone consistency |
| API computation | Hybrid + Redis cache | On-demand SQL | Test harness requires immediate consistency |
| Tracker max_age | 50 frames | 30 frames | Prevents cross-person track misassignment at entry |
| Anomaly detection | Background scheduler | On-demand per request | Single-node submission; scheduler adds untestable complexity |
