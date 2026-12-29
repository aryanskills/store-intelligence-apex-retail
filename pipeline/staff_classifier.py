"""
Staff classification module.

Hybrid approach using three signals:

Signal 1 — Uniform appearance embedding
  Store staff wear distinctive uniforms. We compute a colour-histogram embedding
  for each detection and compare against a small set of "staff template"
  embeddings extracted from known-staff crops.
  Threshold: cosine_similarity > UNIFORM_SIMILARITY_THRESHOLD → staff candidate

Signal 2 — Persistent presence duration
  Customers visit for minutes; staff are present for hours.
  If a track_id has been active for > STAFF_PRESENCE_MINUTES continuously,
  it is classified as staff.

Signal 3 — Cross-zone frequency
  Staff move between all zones repeatedly. Customers typically follow
  a forward path (entry → zone → billing → exit).
  If a visitor_id has entered > STAFF_ZONE_CHANGE_THRESHOLD distinct zones
  within a single session, it is likely staff.

Any ONE signal being positive raises is_staff=True.
This is conservative (some false positives) but the spec penalises
staff appearing in customer metrics more than over-exclusion.

Confidence: is_staff classification carries a confidence level based on
how many signals fired. 1 signal = 0.6, 2 signals = 0.8, 3 signals = 0.95.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

UNIFORM_SIMILARITY_THRESHOLD = 0.72
STAFF_PRESENCE_MINUTES = 60         # track present > 60 min → staff
STAFF_ZONE_CHANGE_THRESHOLD = 8     # visited > 8 distinct zones → likely staff


@dataclass
class TrackStats:
    track_id: int
    visitor_id: str
    first_seen_ts: float
    last_seen_ts: float
    zones_visited: set = field(default_factory=set)
    is_staff: bool = False
    staff_confidence: float = 0.0
    staff_signals: list[str] = field(default_factory=list)


class StaffClassifier:
    """
    Maintains per-track statistics and classifies staff using hybrid signals.
    """

    def __init__(self) -> None:
        self._track_stats: dict[int, TrackStats] = {}
        # Staff uniform templates (loaded from sample crops or pre-computed)
        self._staff_templates: list[np.ndarray] = []
        self._load_default_templates()

    def _load_default_templates(self) -> None:
        """
        In production, these would be loaded from a curated set of
        staff uniform crop embeddings. Here we use a placeholder
        that produces a valid (if not very accurate) template.
        """
        # Placeholder: uniform purple/branded colour histogram
        # In deployment: extract from first-hour footage of known staff
        rng = np.random.default_rng(42)
        for _ in range(3):
            t = rng.random(1024).astype(np.float32)
            t /= np.linalg.norm(t) + 1e-6
            self._staff_templates.append(t)

    def add_staff_template(self, embedding: np.ndarray) -> None:
        normed = embedding / (np.linalg.norm(embedding) + 1e-6)
        self._staff_templates.append(normed)

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def update_track(
        self,
        track_id: int,
        visitor_id: str,
        timestamp_s: float,
        zone_id: Optional[str],
        appearance_embedding: Optional[np.ndarray] = None,
    ) -> TrackStats:
        if track_id not in self._track_stats:
            self._track_stats[track_id] = TrackStats(
                track_id=track_id,
                visitor_id=visitor_id,
                first_seen_ts=timestamp_s,
                last_seen_ts=timestamp_s,
            )

        stats = self._track_stats[track_id]
        stats.last_seen_ts = timestamp_s
        if zone_id:
            stats.zones_visited.add(zone_id)

        signals: list[str] = []

        # Signal 1: Uniform similarity
        if appearance_embedding is not None and self._staff_templates:
            compatible = [
                float(np.dot(appearance_embedding, t))
                for t in self._staff_templates
                if appearance_embedding.shape == t.shape
            ]
            if compatible and max(compatible) >= UNIFORM_SIMILARITY_THRESHOLD:
                signals.append("UNIFORM_MATCH")

        # Signal 2: Persistent presence
        presence_min = (stats.last_seen_ts - stats.first_seen_ts) / 60.0
        if presence_min >= STAFF_PRESENCE_MINUTES:
            signals.append("PERSISTENT_PRESENCE")

        # Signal 3: Cross-zone frequency
        if len(stats.zones_visited) >= STAFF_ZONE_CHANGE_THRESHOLD:
            signals.append("HIGH_ZONE_CHURN")

        if signals:
            stats.is_staff = True
            stats.staff_signals = signals
            n = len(signals)
            stats.staff_confidence = 0.6 + (n - 1) * 0.175  # 0.6, 0.775, 0.95
        else:
            # Only override to False if never classified as staff
            if not stats.is_staff:
                stats.is_staff = False
                stats.staff_confidence = 0.0

        self._track_stats[track_id] = stats
        return stats

    def is_staff(self, track_id: int) -> tuple[bool, float]:
        """Returns (is_staff, confidence) for a track."""
        stats = self._track_stats.get(track_id)
        if stats is None:
            return False, 0.0
        return stats.is_staff, stats.staff_confidence

    def get_stats(self, track_id: int) -> Optional[TrackStats]:
        return self._track_stats.get(track_id)
