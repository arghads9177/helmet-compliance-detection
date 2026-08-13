from datetime import datetime

from pydantic import BaseModel


class StatusResponse(BaseModel):
    camera_connected: bool
    camera_url: str | None
    fps: float
    compliance_state: str
    person_count: int
    helmet_count: int
    no_helmet_count: int
    total_violations: int
    last_violation_time: datetime | None
    model_version: str
    frame_width: int
    frame_height: int
    zone_mode: str
    zone_name: str | None
    persons_outside_zone: int
