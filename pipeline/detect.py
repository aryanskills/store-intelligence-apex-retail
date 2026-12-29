"""
Main detection pipeline.

Processes CCTV video clips frame-by-frame:
  1. Detect persons (YOLOv8s)
  2. Track across frames (ByteTrack)
  3. Assign ReID tokens (OSNet embeddings)
  4. Classify staff (hybrid signals)
  5. Assign zones (polygon containment)
  6. Emit structured events

Output: JSONL file where each line is a StoreEvent JSON object.

Usage:
  python pipeline/detect.py \
    --video /path/to/CAM_3_entry.mp4 \
    --camera-id CAM_3_ENTRY \
    --store-id STORE_BLR_002 \
    --output events.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np


# ---------------------------------------------------------------------------
# PersonDetector (YOLOv8s wrapper)
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class Detection:
    x1: float; y1: float; x2: float; y2: float
    confidence: float; frame_idx: int; class_id: int = 0

    @property
    def cx(self): return (self.x1 + self.x2) / 2
    @property
    def cy(self): return (self.y1 + self.y2) / 2
    @property
    def width(self): return self.x2 - self.x1
    @property
    def height(self): return self.y2 - self.y1


class PersonDetector:
    PERSON_CLASS_ID = 0

    def __init__(self, model_path="yolov8s.pt", conf_threshold=0.25,
                 iou_threshold=0.45, device="cpu"):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self._model = None

    def _load(self):
        from ultralytics import YOLO
        self._model = YOLO(self.model_path)

    def detect_frame(self, frame, frame_idx=0):
        if self._model is None:
            self._load()
        results = self._model.predict(
            source=frame, conf=self.conf_threshold, iou=self.iou_threshold,
            classes=[self.PERSON_CLASS_ID], device=self.device, verbose=False,
        )
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if int(box.cls[0]) != self.PERSON_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2,
                                            confidence=float(box.conf[0]),
                                            frame_idx=frame_idx))
        return detections


# ---------------------------------------------------------------------------
# Main processing function
# ---------------------------------------------------------------------------

def process_video(
    video_path, camera_id, store_id, output_path,
    layout_path=None, clip_start_dt=None, api_url=None,
    batch_size=100, device="cpu", skip_frames=2,
    reid_cache_path=None,
):
    import cv2
    from pipeline.tracker import ByteTracker
    from pipeline.reid import ReIDModule
    from pipeline.staff_classifier import StaffClassifier
    from pipeline.zones import ZoneMapper
    from pipeline.event_emitter import EventEmitter

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[{camera_id}] {total_frames} frames @ {fps:.1f}fps ({frame_width}x{frame_height})")

    detector = PersonDetector(conf_threshold=0.25, device=device)
    tracker = ByteTracker(max_age=30, min_hits=3)
    reid = ReIDModule(use_fallback=True)
    if reid_cache_path:
        reid.load_cache(reid_cache_path)
    staff_clf = StaffClassifier()
    zone_mapper = ZoneMapper(layout_path=layout_path, frame_width=frame_width, frame_height=frame_height)
    emitter = EventEmitter(
        store_id=store_id, camera_id=camera_id, fps=fps,
        clip_start_dt=clip_start_dt or datetime.now(timezone.utc),
    )

    track_to_visitor: dict[int, str] = {}
    track_to_zone: dict[int, Optional[str]] = {}
    track_cy_history: dict[int, list[float]] = {}
    is_entry_camera = any(k in camera_id.upper() for k in ["ENTRY", "CAM_3"])

    event_buffer = []
    total_events = 0
    frame_idx = 0
    output_file = open(output_path, "a")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % skip_frames != 0:
                continue

            detections = detector.detect_frame(frame, frame_idx=frame_idx)
            tracked = tracker.update(detections)

            for track_id, det in tracked:
                if track_id not in track_to_visitor:
                    new_vid = f"VIS_{uuid.uuid4().hex[:8].upper()}"
                    crop = _get_crop(frame, det, frame_width, frame_height)
                    ts_unix = emitter._frame_to_ts(frame_idx).timestamp()
                    visitor_id, is_reentry, is_dup = reid.match_or_register(
                        crop=crop, camera_id=camera_id,
                        current_ts=ts_unix, new_visitor_id=new_vid,
                    )
                    track_to_visitor[track_id] = visitor_id
                    if is_dup:
                        cached = reid._cache.get(visitor_id)
                        emitter.ensure_visitor(
                            visitor_id=visitor_id,
                            frame_idx=frame_idx,
                            is_staff=cached.is_staff if cached else False,
                        )
                    else:
                        reentry_gap = None
                        if is_reentry:
                            cached = reid._cache.get(visitor_id)
                            if cached:
                                reentry_gap = cached.last_reentry_gap_s
                        entry_evt = emitter.on_entry(
                            visitor_id=visitor_id, frame_idx=frame_idx,
                            confidence=det.confidence, is_reentry=is_reentry,
                            reentry_gap_s=reentry_gap,
                        )
                        _write_event(entry_evt, output_file, event_buffer)
                        total_events += 1

                visitor_id = track_to_visitor[track_id]
                crop = _get_crop(frame, det, frame_width, frame_height)
                emb = reid._extract_embedding(crop) if crop.size > 0 else None
                ts_unix = emitter._frame_to_ts(frame_idx).timestamp()
                stats = staff_clf.update_track(
                    track_id=track_id, visitor_id=visitor_id,
                    timestamp_s=ts_unix, zone_id=track_to_zone.get(track_id),
                    appearance_embedding=emb,
                )
                if stats.is_staff and visitor_id in emitter._visitor_states:
                    emitter._visitor_states[visitor_id].is_staff = True
                    reid.mark_staff(visitor_id)

                zone = zone_mapper.assign_zone(det.cx, det.cy, camera_id)
                new_zone_id = zone.zone_id if zone else None
                sku_zone = zone.sku_zone if zone else None

                if is_entry_camera:
                    track_cy_history.setdefault(track_id, []).append(det.cy)
                    history = track_cy_history[track_id]
                    if len(history) >= 5:
                        dy = history[-1] - history[-5]
                        if abs(dy) > frame_height * 0.15 and dy < 0:
                            if visitor_id in emitter._visitor_states:
                                exit_evt = emitter.on_exit(visitor_id=visitor_id,
                                                           frame_idx=frame_idx, confidence=det.confidence)
                                _write_event(exit_evt, output_file, event_buffer)
                                total_events += 1
                                reid.mark_exited(visitor_id, ts_unix)
                                del track_to_visitor[track_id]
                                track_to_zone.pop(track_id, None)
                                track_cy_history.pop(track_id, None)
                                continue

                if new_zone_id != track_to_zone.get(track_id):
                    zone_events = emitter.on_zone_change(
                        visitor_id=visitor_id, new_zone_id=new_zone_id,
                        frame_idx=frame_idx, confidence=det.confidence, sku_zone=sku_zone,
                    )
                    for evt in zone_events:
                        _write_event(evt, output_file, event_buffer)
                        total_events += 1
                    track_to_zone[track_id] = new_zone_id

            # Flush lost tracks
            active_ids = {t for t, _ in tracked}
            for tid in set(track_to_visitor) - active_ids:
                vid = track_to_visitor.pop(tid)
                if vid in emitter._visitor_states:
                    exit_evt = emitter.on_exit(visitor_id=vid, frame_idx=frame_idx, confidence=0.5)
                    _write_event(exit_evt, output_file, event_buffer)
                    total_events += 1
                    reid.mark_exited(vid, emitter._frame_to_ts(frame_idx).timestamp())
                track_to_zone.pop(tid, None)
                track_cy_history.pop(tid, None)

            if api_url and len(event_buffer) >= batch_size:
                _flush_to_api(event_buffer, api_url)
                event_buffer.clear()
    finally:
        cap.release()
        if reid_cache_path:
            reid.save_cache(reid_cache_path)
        if api_url and event_buffer:
            _flush_to_api(event_buffer, api_url)
        output_file.close()

    print(f"[{camera_id}] Done. {total_events} events emitted.")
    return total_events


def _get_crop(frame, det, fw, fh):
    x1, y1 = max(0, int(det.x1)), max(0, int(det.y1))
    x2, y2 = min(fw, int(det.x2)), min(fh, int(det.y2))
    if y2 > y1 and x2 > x1:
        return frame[y1:y2, x1:x2]
    return np.zeros((64, 32, 3), dtype=np.uint8)


def _write_event(evt, file, buffer):
    line = evt.model_dump_json() + "\n"
    file.write(line)
    file.flush()
    buffer.append(json.loads(line))


def _flush_to_api(events, api_url):
    try:
        import httpx
        r = httpx.post(f"{api_url}/events/ingest", json={"events": events}, timeout=30)
        resp = r.json()
        print(f"[API] accepted={resp['accepted']} dupes={resp['duplicates']} errors={resp['errors']}")
    except Exception as exc:
        print(f"[API] flush error: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Store Intelligence Detection Pipeline")
    parser.add_argument("--video", required=True)
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--store-id", default="STORE_BLR_002")
    parser.add_argument("--output", default="events.jsonl")
    parser.add_argument("--layout", default=None)
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--skip-frames", type=int, default=2)
    parser.add_argument("--start-time", default=None)
    parser.add_argument("--reid-cache", default=None)
    args = parser.parse_args()

    start_dt = None
    if args.start_time:
        start_dt = datetime.fromisoformat(args.start_time.replace("Z", "+00:00"))

    process_video(
        video_path=args.video, camera_id=args.camera_id, store_id=args.store_id,
        output_path=args.output, layout_path=args.layout, clip_start_dt=start_dt,
        api_url=args.api_url, device=args.device, skip_frames=args.skip_frames,
        reid_cache_path=args.reid_cache,
    )


if __name__ == "__main__":
    main()
