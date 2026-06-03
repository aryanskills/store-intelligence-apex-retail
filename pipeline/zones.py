"""
Zone assignment module.

Maps a (cx, cy) point in frame coordinates to a named zone using
polygon containment tests.

Zone definitions are loaded from store_layout.json.
Each camera in the layout has its own coordinate space.

Special zones:
  ENTRY_THRESHOLD — vertical line/region near door used for entry/exit direction detection
  BILLING_AREA    — checkout counter region

Entry vs Exit determination:
  We use the y-direction of motion across the ENTRY_THRESHOLD line.
  If centroid moves from outside-store to inside-store → ENTRY.
  If it moves from inside-store to outside-store → EXIT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Zone:
    zone_id: str
    zone_name: str
    camera_id: str
    polygon: np.ndarray          # shape (N, 2) float32
    is_entry_zone: bool = False
    is_billing_zone: bool = False
    sku_zone: Optional[str] = None

    def contains(self, cx: float, cy: float) -> bool:
        """Point-in-polygon test using cv2.pointPolygonTest."""
        import cv2
        pt = (float(cx), float(cy))
        result = cv2.pointPolygonTest(self.polygon, pt, measureDist=False)
        return result >= 0


@dataclass
class EntryThreshold:
    """
    Virtual line across the entrance used to determine ENTRY vs EXIT.
    Direction is determined by which side of the line the centroid was on
    in the previous frame vs current frame.
    """
    camera_id: str
    # Two points defining the threshold line
    x1: float
    y1: float
    x2: float
    y2: float
    # "inside" side: y > threshold_y means inside store (for horizontal doors)
    inside_is_below: bool = True


class ZoneMapper:
    """
    Maps detections to zones for a given store.
    Loaded once from store_layout.json at pipeline startup.
    """

    # Fallback layout derived from the provided Store_1 layout image
    # Zone polygons are in normalised [0,1] coordinates relative to frame dims
    DEFAULT_LAYOUT = {
        "store_id": "STORE_BLR_002",
        "cameras": {
            "CAM_3_ENTRY": {
                "zones": [
                    {
                        "zone_id": "ENTRY",
                        "zone_name": "Entry/Exit Threshold",
                        "is_entry_zone": True,
                        "is_billing_zone": False,
                        "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 0.25]],
                    }
                ]
            },
            "CAM_1_ZONE": {
                "zones": [
                    {
                        "zone_id": "FOH",
                        "zone_name": "Front of House",
                        "polygon_norm": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]],
                        "sku_zone": "GENERAL",
                    },
                    {
                        "zone_id": "SKINCARE",
                        "zone_name": "Skincare Shelf",
                        "polygon_norm": [[0.0, 0.0], [0.45, 0.0], [0.45, 0.2], [0.0, 0.2]],
                        "sku_zone": "SKINCARE",
                    },
                    {
                        "zone_id": "MAKEUP",
                        "zone_name": "Makeup Unit",
                        "polygon_norm": [[0.35, 0.25], [0.65, 0.25], [0.65, 0.75], [0.35, 0.75]],
                        "sku_zone": "MAKEUP",
                    },
                    {
                        "zone_id": "FRAGRANCE",
                        "zone_name": "Fragrance Counter",
                        "polygon_norm": [[0.25, 0.35], [0.45, 0.35], [0.45, 0.65], [0.25, 0.65]],
                        "sku_zone": "FRAGRANCE",
                    },
                ]
            },
            "CAM_2_ZONE": {
                "zones": [
                    {
                        "zone_id": "LOREAL",
                        "zone_name": "L'Oreal Zone",
                        "polygon_norm": [[0.55, 0.6], [0.85, 0.6], [0.85, 1.0], [0.55, 1.0]],
                        "sku_zone": "HAIRCARE",
                    },
                    {
                        "zone_id": "MENS",
                        "zone_name": "Men's Zone",
                        "polygon_norm": [[0.35, 0.6], [0.55, 0.6], [0.55, 1.0], [0.35, 1.0]],
                        "sku_zone": "MENS",
                    },
                ]
            },
            "CAM_5_BILLING": {
                "zones": [
                    {
                        "zone_id": "BILLING",
                        "zone_name": "Cash Counter / Billing",
                        "is_billing_zone": True,
                        "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        "sku_zone": None,
                    }
                ]
            },
        }
    }

    def __init__(
        self,
        layout_path: Optional[str] = None,
        frame_width: int = 1920,
        frame_height: int = 1080,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._zones: dict[str, list[Zone]] = {}   # camera_id → [Zone]

        layout = self.DEFAULT_LAYOUT
        if layout_path and Path(layout_path).exists():
            with open(layout_path) as f:
                loaded = json.load(f)
                if loaded:
                    layout = loaded

        self._load_layout(layout)

    def _load_layout(self, layout: dict) -> None:
        for camera_id, cam_data in layout.get("cameras", {}).items():
            zones = []
            for z in cam_data.get("zones", []):
                poly_norm = np.array(z["polygon_norm"], dtype=np.float32)
                # Scale from [0,1] to pixel coordinates
                poly_px = poly_norm * np.array(
                    [self.frame_width, self.frame_height], dtype=np.float32
                )
                zones.append(Zone(
                    zone_id=z["zone_id"],
                    zone_name=z.get("zone_name", z["zone_id"]),
                    camera_id=camera_id,
                    polygon=poly_px.reshape(-1, 1, 2).astype(np.int32),
                    is_entry_zone=z.get("is_entry_zone", False),
                    is_billing_zone=z.get("is_billing_zone", False),
                    sku_zone=z.get("sku_zone"),
                ))
            self._zones[camera_id] = zones

    def get_zones_for_camera(self, camera_id: str) -> list[Zone]:
        # Try exact match first, then partial (CAM_1 matches CAM_1_ZONE)
        if camera_id in self._zones:
            return self._zones[camera_id]
        for key in self._zones:
            if camera_id in key or key in camera_id:
                return self._zones[key]
        return []

    def assign_zone(self, cx: float, cy: float, camera_id: str) -> Optional[Zone]:
        """Return the first zone containing (cx, cy) for this camera."""
        for zone in self.get_zones_for_camera(camera_id):
            if zone.contains(cx, cy):
                return zone
        return None

    def is_entry_region(self, cy: float, camera_id: str, threshold_pct: float = 0.25) -> bool:
        """Heuristic: top N% of entry camera frame = entry/exit threshold."""
        return cy < self.frame_height * threshold_pct
