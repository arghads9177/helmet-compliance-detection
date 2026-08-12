from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class PolygonSchema(BaseModel):
    name: str
    points: list[tuple[float, float]]  # normalized [0, 1], relative to the camera frame


class ZoneSettingsRequest(BaseModel):
    mode: Literal["full_camera", "polygon"]
    polygon: PolygonSchema | None = None


class ZoneSettingsResponse(BaseModel):
    mode: str
    polygon: PolygonSchema | None
    updated_at: datetime | None
    frame_width: int
    frame_height: int
    config_error: str | None
