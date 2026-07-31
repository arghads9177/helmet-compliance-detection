export interface CameraConnectResponse {
  camera_url: string;
  camera_connected: boolean;
  message: string;
}

export interface CameraDisconnectResponse {
  camera_connected: boolean;
  message: string;
}
