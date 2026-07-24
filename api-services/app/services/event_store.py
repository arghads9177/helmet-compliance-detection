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


@dataclass
class EventRecord:
    event_id: str
    camera_id: str
    event_type: str
    detection: list[dict]
    timestamp: str
    snapshot: str | None

    def to_dict(self) -> dict:
        return {
            "eventId": self.event_id,
            "cameraId": self.camera_id,
            "eventType": self.event_type,
            "detection": self.detection,
            "timestamp": self.timestamp,
            "snapshot": self.snapshot,
        }


class EventStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.execute(_SCHEMA)
        self._connection.commit()

    def add_event(
        self,
        camera_id: str,
        event_type: str,
        detection: list[dict],
        timestamp: datetime,
        snapshot: str | None,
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
        )
        self._connection.execute(
            "INSERT INTO events (event_id, camera_id, event_type, detection, timestamp, snapshot) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                record.event_id,
                record.camera_id,
                record.event_type,
                json.dumps(record.detection),
                record.timestamp,
                record.snapshot,
            ),
        )
        self._connection.commit()
        logger.info("Stored event %s (%s)", record.event_id, record.event_type)
        return record

    def list_events(self, limit: int, offset: int = 0) -> list[EventRecord]:
        rows = self._connection.execute(
            "SELECT event_id, camera_id, event_type, detection, timestamp, snapshot "
            "FROM events ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_event(self, event_id: str) -> EventRecord | None:
        row = self._connection.execute(
            "SELECT event_id, camera_id, event_type, detection, timestamp, snapshot "
            "FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return self._row_to_record(row) if row else None

    @staticmethod
    def _row_to_record(row: tuple) -> EventRecord:
        event_id, camera_id, event_type, detection, timestamp, snapshot = row
        return EventRecord(
            event_id=event_id,
            camera_id=camera_id,
            event_type=event_type,
            detection=json.loads(detection),
            timestamp=timestamp,
            snapshot=snapshot,
        )

    def close(self) -> None:
        self._connection.close()
