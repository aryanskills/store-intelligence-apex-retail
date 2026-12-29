"""
Event emitter.

Converts tracker + zone assignment state into structured StoreEvent objects.

State machine per visitor_id:
  - First detection at entry threshold → ENTRY
  - Moving into a zone → ZONE_ENTER
  - Dwell in zone 30s+ → ZONE_DWELL (repeated every 30s)
  - Leaving a zone → ZONE_EXIT
  - Entering billing zone (queue_depth > 0) → BILLING_QUEUE_JOIN
  - Leaving billing without transaction → BILLING_QUEUE_ABANDON (deferred)
  - Detection at entry threshold moving outward → EXIT
  - Reappearing after EXIT → REENTRY
  - Group entry → N ENTRY events for N individuals

Group handling:
  When multiple new tracks appear within GROUP_TIME_WINDOW_MS of each other
  at the entry threshold, they are assigned a shared group_id.
  Each person still gets their own ENTRY event (not one group ENTRY).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.models import EventMetadata, EventType, StoreEvent

DWELL_EMIT_INTERVAL_SECONDS = 30
GROUP_TIME_WINDOW_MS = 3000        # tracks appearing within 3s at entry = group
BILLING_ZONES = {"BILLING", "CASH_COUNTER", "CHECKOUT", "POS", "BILLING_AREA"}


def _is_billing(zone_id: Optional[str]) -> bool:
    if not zone_id:
        return False
    return zone_id.upper() in BILLING_ZONES or "BILLING" in zone_id.upper()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class VisitorState:
    visitor_id: str
    store_id: str
    camera_id: str
    current_zone: Optional[str] = None
    zone_enter_ts: Optional[float] = None    # unix timestamp
    last_dwell_emit_ts: Optional[float] = None
    session_seq: int = 0
    is_staff: bool = False
    staff_confidence: float = 0.0
    group_id: Optional[str] = None
    group_size: Optional[int] = None
    in_billing: bool = False
    entered_ts: Optional[float] = None


class EventEmitter:
    """
    Stateful event emitter.
    One instance per camera per processing run.
    """

    def __init__(
        self,
        store_id: str,
        camera_id: str,
        fps: float = 15.0,
        clip_start_dt: Optional[datetime] = None,
    ) -> None:
        self.store_id = store_id
        self.camera_id = camera_id
        self.fps = fps
        self.clip_start_dt = clip_start_dt or _utcnow()

        self._visitor_states: dict[str, VisitorState] = {}
        self._recent_entries: list[tuple[float, str]] = []  # (ts, visitor_id)
        self._current_billing_occupancy: int = 0
        self._emitted_events: list[StoreEvent] = []

    def _frame_to_ts(self, frame_idx: int) -> datetime:
        offset_s = frame_idx / self.fps
        from datetime import timedelta
        return self.clip_start_dt + timedelta(seconds=offset_s)

    def _next_seq(self, visitor_id: str) -> int:
        state = self._visitor_states.get(visitor_id)
        if state:
            state.session_seq += 1
            return state.session_seq
        return 1

    def _make_event(
        self,
        visitor_id: str,
        event_type: EventType,
        frame_idx: int,
        zone_id: Optional[str],
        dwell_ms: int,
        confidence: float,
        is_reentry: bool = False,
        reentry_gap_s: Optional[float] = None,
        **meta_kwargs,
    ) -> StoreEvent:
        state = self._visitor_states.get(visitor_id)
        is_staff = state.is_staff if state else False
        group_id = state.group_id if state else None
        group_size = state.group_size if state else None

        meta = EventMetadata(
            session_seq=self._next_seq(visitor_id),
            group_id=group_id,
            group_size=group_size,
            reentry_gap_seconds=reentry_gap_s,
            **meta_kwargs,
        )

        return StoreEvent(
            event_id=str(uuid.uuid4()),
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=visitor_id,
            event_type=event_type,
            timestamp=self._frame_to_ts(frame_idx),
            zone_id=zone_id,
            dwell_ms=dwell_ms,
            is_staff=is_staff,
            confidence=round(confidence, 4),
            metadata=meta,
        )

    # ------------------------------------------------------------------
    # Public API — called by the main pipeline loop
    # ------------------------------------------------------------------

    def ensure_visitor(
        self,
        visitor_id: str,
        frame_idx: int = 0,
        is_staff: bool = False,
    ) -> VisitorState:
        """Ensure a VisitorState exists for cross-camera deduplicated visitors."""
        if visitor_id not in self._visitor_states:
            self._visitor_states[visitor_id] = VisitorState(
                visitor_id=visitor_id,
                store_id=self.store_id,
                camera_id=self.camera_id,
                is_staff=is_staff,
                entered_ts=self._frame_to_ts(frame_idx).timestamp(),
            )
        return self._visitor_states[visitor_id]

    def on_entry(
        self,
        visitor_id: str,
        frame_idx: int,
        confidence: float,
        is_reentry: bool = False,
        reentry_gap_s: Optional[float] = None,
        is_staff: bool = False,
        staff_confidence: float = 0.0,
    ) -> StoreEvent:
        ts_unix = self._frame_to_ts(frame_idx).timestamp()

        # Group detection: check recent entries within GROUP_TIME_WINDOW_MS
        recent = [
            vid for ts, vid in self._recent_entries
            if (ts_unix - ts) * 1000 <= GROUP_TIME_WINDOW_MS
        ]
        group_id: Optional[str] = None
        group_size: Optional[int] = None
        if recent:
            # Find or create a group_id shared with recent entrants
            existing_group = None
            for vid in recent:
                s = self._visitor_states.get(vid)
                if s and s.group_id:
                    existing_group = s.group_id
                    break
            group_id = existing_group or f"GRP_{uuid.uuid4().hex[:8]}"
            group_size = len(recent) + 1
            # Backfill group info to recent entrants
            for vid in recent:
                if vid in self._visitor_states:
                    self._visitor_states[vid].group_id = group_id
                    self._visitor_states[vid].group_size = group_size

        self._visitor_states[visitor_id] = VisitorState(
            visitor_id=visitor_id,
            store_id=self.store_id,
            camera_id=self.camera_id,
            is_staff=is_staff,
            staff_confidence=staff_confidence,
            group_id=group_id,
            group_size=group_size,
            entered_ts=ts_unix,
        )
        self._recent_entries.append((ts_unix, visitor_id))
        # Prune stale recent entries
        self._recent_entries = [
            (t, v) for t, v in self._recent_entries
            if (ts_unix - t) * 1000 <= GROUP_TIME_WINDOW_MS * 2
        ]

        event_type = EventType.REENTRY if is_reentry else EventType.ENTRY
        evt = self._make_event(
            visitor_id=visitor_id,
            event_type=event_type,
            frame_idx=frame_idx,
            zone_id=None,
            dwell_ms=0,
            confidence=confidence,
            is_reentry=is_reentry,
            reentry_gap_s=reentry_gap_s,
        )
        self._emitted_events.append(evt)
        return evt

    def on_exit(
        self,
        visitor_id: str,
        frame_idx: int,
        confidence: float,
    ) -> StoreEvent:
        state = self._visitor_states.get(visitor_id)
        prev_zone = state.current_zone if state else None

        # Close current zone if open
        zone_events = self._close_zone(visitor_id, frame_idx)
        self._emitted_events.extend(zone_events)

        evt = self._make_event(
            visitor_id=visitor_id,
            event_type=EventType.EXIT,
            frame_idx=frame_idx,
            zone_id=None,
            dwell_ms=0,
            confidence=confidence,
        )
        self._emitted_events.append(evt)

        # Clean up billing occupancy
        if state and state.in_billing:
            state.in_billing = False
            self._current_billing_occupancy = max(0, self._current_billing_occupancy - 1)
            # Emit BILLING_QUEUE_ABANDON — POS correlation is deferred to the API
            abandon_evt = self._make_event(
                visitor_id=visitor_id,
                event_type=EventType.BILLING_QUEUE_ABANDON,
                frame_idx=frame_idx,
                zone_id=prev_zone or "BILLING",
                dwell_ms=0,
                confidence=confidence,
            )
            self._emitted_events.append(abandon_evt)

        return evt

    def on_zone_change(
        self,
        visitor_id: str,
        new_zone_id: Optional[str],
        frame_idx: int,
        confidence: float,
        sku_zone: Optional[str] = None,
    ) -> list[StoreEvent]:
        events: list[StoreEvent] = []
        state = self._visitor_states.get(visitor_id)
        if state is None:
            return events

        ts_unix = self._frame_to_ts(frame_idx).timestamp()

        # Exit previous zone
        if state.current_zone and state.current_zone != new_zone_id:
            zone_events = self._close_zone(visitor_id, frame_idx)
            events.extend(zone_events)

            # Billing zone exit
            if _is_billing(state.current_zone):
                state.in_billing = False
                self._current_billing_occupancy = max(0, self._current_billing_occupancy - 1)

        # Enter new zone
        if new_zone_id and new_zone_id != state.current_zone:
            state.current_zone = new_zone_id
            state.zone_enter_ts = ts_unix
            state.last_dwell_emit_ts = ts_unix

            # Billing zone entry
            if _is_billing(new_zone_id):
                state.in_billing = True
                self._current_billing_occupancy += 1

                if self._current_billing_occupancy > 0:
                    evt = self._make_event(
                        visitor_id=visitor_id,
                        event_type=EventType.BILLING_QUEUE_JOIN,
                        frame_idx=frame_idx,
                        zone_id=new_zone_id,
                        dwell_ms=0,
                        confidence=confidence,
                        queue_depth=self._current_billing_occupancy,
                        sku_zone=sku_zone,
                    )
                    events.append(evt)
                    self._emitted_events.append(evt)
                    return events

            evt = self._make_event(
                visitor_id=visitor_id,
                event_type=EventType.ZONE_ENTER,
                frame_idx=frame_idx,
                zone_id=new_zone_id,
                dwell_ms=0,
                confidence=confidence,
                sku_zone=sku_zone,
            )
            events.append(evt)
            self._emitted_events.append(evt)

        # Dwell emit — every 30s of continued presence in same zone
        elif new_zone_id and new_zone_id == state.current_zone:
            if (
                state.last_dwell_emit_ts
                and (ts_unix - state.last_dwell_emit_ts) >= DWELL_EMIT_INTERVAL_SECONDS
            ):
                dwell_ms = int((ts_unix - (state.zone_enter_ts or ts_unix)) * 1000)
                evt = self._make_event(
                    visitor_id=visitor_id,
                    event_type=EventType.ZONE_DWELL,
                    frame_idx=frame_idx,
                    zone_id=new_zone_id,
                    dwell_ms=dwell_ms,
                    confidence=confidence,
                    sku_zone=sku_zone,
                )
                events.append(evt)
                self._emitted_events.append(evt)
                state.last_dwell_emit_ts = ts_unix

        return events

    def _close_zone(self, visitor_id: str, frame_idx: int) -> list[StoreEvent]:
        events: list[StoreEvent] = []
        state = self._visitor_states.get(visitor_id)
        if not state or not state.current_zone:
            return events

        ts_unix = self._frame_to_ts(frame_idx).timestamp()
        dwell_ms = int(
            (ts_unix - (state.zone_enter_ts or ts_unix)) * 1000
        )

        evt = self._make_event(
            visitor_id=state.visitor_id,
            event_type=EventType.ZONE_EXIT,
            frame_idx=frame_idx,
            zone_id=state.current_zone,
            dwell_ms=dwell_ms,
            confidence=1.0,
        )
        events.append(evt)
        state.current_zone = None
        state.zone_enter_ts = None
        return events

    def flush_events(self) -> list[StoreEvent]:
        """Return and clear all accumulated events."""
        events = list(self._emitted_events)
        self._emitted_events.clear()
        return events
