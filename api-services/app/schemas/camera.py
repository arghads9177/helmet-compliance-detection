from pydantic import BaseModel


class CameraConnectRequest(BaseModel):
    camera_url: str


class CameraConnectResponse(BaseModel):
    camera_url: str
    camera_connected: bool
    message: str


class CameraDisconnectResponse(BaseModel):
    camera_connected: bool
    message: str
