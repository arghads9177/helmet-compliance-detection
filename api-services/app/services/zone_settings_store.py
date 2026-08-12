"""Persists the operator's zone mode/polygon choice outside configs/*.yaml (which are
committed, comment-heavy, and read through an lru_cache -- a runtime writer would
clobber comments and the cached read would go stale, see
.claude/feature-specs/zone-settings-and-tracking.md §0.3/§B.2).

A fresh install (file absent) and any corrupt/invalid file both fall back to the same
`full_camera` default rather than crashing the API (document §26); the difference is
only that a corrupt file also populates `last_error` so the route can surface it to the
operator, while a missing file is just "nothing configured yet".
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ml.postprocessing.zone import Polygon, ZoneMode, validate_polygon

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_LOAD_ERRORS = (json.JSONDecodeError, KeyError, ValueError, TypeError)


@dataclass
class ZoneSettings:
    mode: ZoneMode
    polygon: Polygon | None
    updated_at: datetime | None
    last_error: str | None = None


class ZoneSettingsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> ZoneSettings:
        if not self.path.exists():
            return ZoneSettings(mode=ZoneMode.FULL_CAMERA, polygon=None, updated_at=None)
        try:
            raw = json.loads(self.path.read_text())
            return self._parse(raw)
        except _LOAD_ERRORS as exc:
            logger.error(
                "Zone settings file %s is corrupt or invalid, falling back to Full Camera View: %s",
                self.path, exc,
            )
            return ZoneSettings(
                mode=ZoneMode.FULL_CAMERA,
                polygon=None,
                updated_at=None,
                last_error=f"Saved zone settings could not be loaded ({exc}); using Full Camera View.",
            )

    def _parse(self, raw: dict) -> ZoneSettings:
        mode = ZoneMode(raw["mode"])
        polygon_raw = raw.get("polygon")
        polygon = None
        if polygon_raw is not None:
            points = [tuple(p) for p in polygon_raw["points"]]
            polygon = Polygon(name=polygon_raw["name"], points=points)

        if mode is ZoneMode.POLYGON:
            if polygon is None:
                raise ValueError("mode is 'polygon' but no polygon is stored")
            errors = validate_polygon(polygon.points)
            if errors:
                raise ValueError(errors[0])

        updated_raw = raw.get("updated_at")
        updated_at = datetime.fromisoformat(updated_raw) if updated_raw else None
        return ZoneSettings(mode=mode, polygon=polygon, updated_at=updated_at)

    def save(self, mode: ZoneMode, polygon: Polygon | None) -> ZoneSettings:
        """Validates then writes atomically (tmp file + os.replace, so a mid-write crash
        can never leave a torn file on disk). Raises ValueError with a UI-ready message
        on a validation failure -- the same validate_polygon() the frontend mirrors, so
        the two never disagree.

        `mode == full_camera` always preserves whatever polygon is currently stored
        (§6/§12: switching modes never deletes the saved zone); `mode == polygon` with no
        polygon in the request reuses the stored one, so re-saving an already-active zone
        needs no redraw.
        """
        current = self.load()
        if mode is ZoneMode.FULL_CAMERA:
            effective_polygon = current.polygon
        else:
            effective_polygon = polygon if polygon is not None else current.polygon
            errors = validate_polygon(effective_polygon.points if effective_polygon else [])
            if errors:
                raise ValueError(errors[0])

        updated_at = datetime.now()
        self._write(mode, effective_polygon, updated_at)
        return ZoneSettings(mode=mode, polygon=effective_polygon, updated_at=updated_at)

    def _write(self, mode: ZoneMode, polygon: Polygon | None, updated_at: datetime) -> None:
        payload = {
            "version": SCHEMA_VERSION,
            "mode": mode.value,
            "polygon": {"name": polygon.name, "points": [list(p) for p in polygon.points]} if polygon else None,
            "updated_at": updated_at.isoformat(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2))
        os.replace(tmp_path, self.path)
