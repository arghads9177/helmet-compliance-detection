"""SQLite-backed event log, schema mirroring spec §12 exactly. Event IDs are
`EVT0001`-style (FR-9 example), derived from the current max row id rather than an
in-memory counter, so the numbering survives an API restart without colliding."""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    camera_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    detection TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    snapshot TEXT
)
"""

# Added by the zone/tracking feature (spec §24/§30): nullable so `ALTER TABLE ADD COLUMN`
# is a pure addition -- every pre-existing row reads back with NULL in these three, no
# rewrite, no data loss. Only run for columns that don't already exist, so re-opening an
# already-migrated database is a no-op.
_MIGRATION_COLUMNS = {
    "track_id": "INTEGER",
    "zone_mode": "TEXT",
    "zone_name": "TEXT",
}


@dataclass
class EventRecord:
    event_id: str
    camera_id: str
    event_type: str
    detection: list[dict]
    timestamp: str
    snapshot: str | None
    track_id: int | None = None
    zone_mode: str | None = None
    zone_name: str | None = None

    def to_dict(self) -> dict:
        return {
            "eventId": self.event_id,
            "cameraId": self.camera_id,
            "eventType": self.event_type,
            "detection": self.detection,
            "timestamp": self.timestamp,
            "snapshot": self.snapshot,
            "trackId": self.track_id,
            "zoneMode": self.zone_mode,
            "zoneName": self.zone_name,
        }


class EventStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.execute(_SCHEMA)
        self._migrate()
        self._connection.commit()

    def _migrate(self) -> None:
        existing = {row[1] for row in self._connection.execute("PRAGMA table_info(events)").fetchall()}
        for column, column_type in _MIGRATION_COLUMNS.items():
            if column not in existing:
                self._connection.execute(f"ALTER TABLE events ADD COLUMN {column} {column_type}")

    def add_event(
        self,
        camera_id: str,
        event_type: str,
        detection: list[dict],
        timestamp: datetime,
        snapshot: str | None,
        track_id: int | None = None,
        zone_mode: str | None = None,
        zone_name: str | None = None,
    ) -> EventRecord:
        row = self._connection.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()
        event_id = f"EVT{row[0] + 1:04d}"
        record = EventRecord(
            event_id=event_id,
            camera_id=camera_id,
            event_type=event_type,
            detection=detection,
            timestamp=timestamp.isoformat(),
            snapshot=snapshot,
            track_id=track_id,
            zone_mode=zone_mode,
            zone_name=zone_name,
        )
        self._connection.execute(
            "INSERT INTO events (event_id, camera_id, event_type, detection, timestamp, snapshot, "
            "track_id, zone_mode, zone_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.event_id,
                record.camera_id,
                record.event_type,
                json.dumps(record.detection),
                record.timestamp,
                record.snapshot,
                record.track_id,
                record.zone_mode,
                record.zone_name,
            ),
        )
        self._connection.commit()
        logger.info("Stored event %s (%s)", record.event_id, record.event_type)
        return record

    def set_snapshot(self, event_id: str, snapshot: str) -> None:
        """Called after save_evidence() writes the file named from this event's own id
        (§24 evidence-filename fix) -- add_event() runs first with snapshot=None purely
        to obtain a unique EVTnnnn id, this fills it in a moment later."""
        self._connection.execute("UPDATE events SET snapshot = ? WHERE event_id = ?", (snapshot, event_id))
        self._connection.commit()

    def list_events(self, limit: int, offset: int = 0) -> list[EventRecord]:
        rows = self._connection.execute(
            "SELECT event_id, camera_id, event_type, detection, timestamp, snapshot, "
            "track_id, zone_mode, zone_name FROM events ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_event(self, event_id: str) -> EventRecord | None:
        row = self._connection.execute(
            "SELECT event_id, camera_id, event_type, detection, timestamp, snapshot, "
            "track_id, zone_mode, zone_name FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return self._row_to_record(row) if row else None

    @staticmethod
    def _row_to_record(row: tuple) -> EventRecord:
        event_id, camera_id, event_type, detection, timestamp, snapshot, track_id, zone_mode, zone_name = row
        return EventRecord(
            event_id=event_id,
            camera_id=camera_id,
            event_type=event_type,
            detection=json.loads(detection),
            timestamp=timestamp,
            snapshot=snapshot,
            track_id=track_id,
            zone_mode=zone_mode,
            zone_name=zone_name,
        )

    def close(self) -> None:
        self._connection.close()
