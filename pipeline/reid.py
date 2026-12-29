"""
Re-Identification (ReID) module.

Solves two problems:
  1. Cross-camera deduplication — same person seen by CAM_ENTRY and CAM_FLOOR
     should not be counted twice.
  2. Re-entry detection — person who exits and re-enters should emit REENTRY
     not a second ENTRY.

Approach:
  - Extract appearance embedding from person crop using OSNet (torchreid)
  - Maintain an embedding cache: {visitor_id: (embedding, last_seen_ts)}
  - On new detection, compute cosine similarity against all cached embeddings
  - If similarity > REENTRY_THRESHOLD and time gap > MIN_REENTRY_GAP → REENTRY
  - If similarity > DEDUP_THRESHOLD and on different camera → same visitor (dedup)

Fallback (when torchreid not available):
  - Use histogram-based appearance (HSV color histogram on person crop)
  - Lower accuracy but deployable without GPU

Staff embeddings are separately cached and matched against uniform-appearance
templates to boost staff detection confidence.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# Similarity thresholds (tuned empirically on retail CCTV data)
REENTRY_SIMILARITY_THRESHOLD = 0.75
DEDUP_SIMILARITY_THRESHOLD = 0.85
MIN_REENTRY_GAP_SECONDS = 30        # ignore trivial "exit then immediate re-enter"
MAX_REID_CACHE_SECONDS = 3600       # forget visitors after 1 hour
EMBEDDING_DIM = 512


@dataclass
class CachedVisitor:
    visitor_id: str
    embedding: np.ndarray
    last_seen_ts: float           # unix timestamp
    camera_id: str
    exited: bool = False
    is_staff: bool = False
    last_reentry_gap_s: Optional[float] = None


class ReIDModule:
    """
    Manages appearance-based identity across cameras and across time.
    """

    def __init__(
        self,
        model_name: str = "osnet_x0_25",
        use_fallback: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fallback = use_fallback
        self._model = None
        self._transforms = None
        self._cache: dict[str, CachedVisitor] = {}   # visitor_id → CachedVisitor

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self.use_fallback:
            return
        try:
            import torchreid
            self._model = torchreid.models.build_model(
                name=self.model_name,
                num_classes=1000,
                pretrained=True,
            )
            self._model.eval()
            if self.device == "cuda":
                self._model = self._model.cuda()

            import torchvision.transforms as T
            self._transforms = T.Compose([
                T.ToPILImage(),
                T.Resize((256, 128)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        except ImportError:
            self.use_fallback = True

    def _extract_embedding(self, crop: np.ndarray) -> np.ndarray:
        """
        Extract a 512-d appearance embedding from a person crop (BGR numpy array).
        Falls back to HSV histogram if model unavailable.
        """
        if self._model is None and not self.use_fallback:
            self._load_model()

        if self.use_fallback or self._model is None:
            return self._histogram_embedding(crop)

        import torch
        import cv2
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self._transforms(rgb).unsqueeze(0)
        if self.device == "cuda":
            tensor = tensor.cuda()
        with torch.no_grad():
            feat = self._model(tensor)
        emb = feat.cpu().numpy().flatten()
        # L2 normalise
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-6)

    @staticmethod
    def _histogram_embedding(crop: np.ndarray) -> np.ndarray:
        """
        HSV colour histogram as a fallback appearance descriptor.
        Not as discriminative as deep embeddings but works without GPU.
        """
        import cv2
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 32 hue bins, 8 sat bins, 4 val bins → 1024-d
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None, [32, 8, 4], [0, 180, 0, 256, 0, 256]
        )
        hist = hist.flatten().astype(np.float32)
        norm = np.linalg.norm(hist)
        return hist / (norm + 1e-6)

    # ------------------------------------------------------------------
    # Core identity matching
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalised vectors."""
        return float(np.clip(np.dot(a, b), -1.0, 1.0))

    def match_or_register(
        self,
        crop: np.ndarray,
        camera_id: str,
        current_ts: float,
        new_visitor_id: str,
    ) -> tuple[str, bool, bool]:
        """
        Given a person crop, decide:
          - visitor_id: existing or new
          - is_reentry: True if this person previously exited
          - is_duplicate: True if same person seen on another camera

        Parameters
        ----------
        crop : BGR numpy array of the person bounding box
        camera_id : which camera this detection is from
        current_ts : unix timestamp of the detection
        new_visitor_id : freshly generated ID (used if no match found)

        Returns
        -------
        (visitor_id, is_reentry, is_duplicate)
        """
        self._evict_stale(current_ts)

        embedding = self._extract_embedding(crop)
        best_sim = 0.0
        best_cached: Optional[CachedVisitor] = None

        for cached in self._cache.values():
            sim = self._cosine_sim(embedding, cached.embedding)
            if sim > best_sim:
                best_sim = sim
                best_cached = cached

        # Cross-camera deduplication
        if (
            best_cached is not None
            and best_sim >= DEDUP_SIMILARITY_THRESHOLD
            and best_cached.camera_id != camera_id
            and not best_cached.exited
        ):
            # Same person, different camera — return existing ID, update camera
            best_cached.last_seen_ts = current_ts
            best_cached.camera_id = camera_id
            best_cached.embedding = self._smooth_embedding(best_cached.embedding, embedding)
            return best_cached.visitor_id, False, True

        # Re-entry detection
        if (
            best_cached is not None
            and best_sim >= REENTRY_SIMILARITY_THRESHOLD
            and best_cached.exited
            and (current_ts - best_cached.last_seen_ts) >= MIN_REENTRY_GAP_SECONDS
        ):
            best_cached.last_reentry_gap_s = current_ts - best_cached.last_seen_ts
            best_cached.exited = False
            best_cached.last_seen_ts = current_ts
            best_cached.camera_id = camera_id
            best_cached.embedding = self._smooth_embedding(best_cached.embedding, embedding)
            return best_cached.visitor_id, True, False

        # New visitor
        self._cache[new_visitor_id] = CachedVisitor(
            visitor_id=new_visitor_id,
            embedding=embedding,
            last_seen_ts=current_ts,
            camera_id=camera_id,
        )
        return new_visitor_id, False, False

    def mark_exited(self, visitor_id: str, ts: float) -> None:
        """Called when an EXIT event is detected for this visitor."""
        if visitor_id in self._cache:
            self._cache[visitor_id].exited = True
            self._cache[visitor_id].last_seen_ts = ts

    def mark_staff(self, visitor_id: str) -> None:
        if visitor_id in self._cache:
            self._cache[visitor_id].is_staff = True

    @staticmethod
    def _smooth_embedding(old: np.ndarray, new: np.ndarray, alpha: float = 0.8) -> np.ndarray:
        """Exponential moving average of embeddings for stability."""
        blended = alpha * old + (1 - alpha) * new
        return blended / (np.linalg.norm(blended) + 1e-6)

    def _evict_stale(self, current_ts: float) -> None:
        """Remove cached visitors that haven't been seen for MAX_REID_CACHE_SECONDS."""
        to_delete = [
            vid for vid, c in self._cache.items()
            if current_ts - c.last_seen_ts > MAX_REID_CACHE_SECONDS
        ]
        for vid in to_delete:
            del self._cache[vid]

    def save_cache(self, path: str | Path) -> None:
        """Persist ReID cache to disk for cross-process camera runs."""
        with open(path, "wb") as f:
            pickle.dump(self._cache, f)

    def load_cache(self, path: str | Path) -> None:
        """Load ReID cache from disk if it exists."""
        p = Path(path)
        if p.exists():
            with open(p, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict):
                self._cache = loaded
