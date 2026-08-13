from pydantic import BaseModel


class DetectionSchema(BaseModel):
    class_name: str
    confidence: float
    box: list[float]


class EventResponse(BaseModel):
    eventId: str
    cameraId: str
    eventType: str
    detection: list[DetectionSchema]
    timestamp: str
    snapshot: str | None
    trackId: int | None = None
    zoneMode: str | None = None
    zoneName: str | None = None


class EventListResponse(BaseModel):
    events: list[EventResponse]
    limit: int
    offset: int
