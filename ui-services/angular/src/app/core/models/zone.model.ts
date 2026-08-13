export type ZoneMode = 'full_camera' | 'polygon';

export interface PolygonZone {
  name: string;
  points: [number, number][]; // normalized [0, 1], relative to the camera frame
}

export interface ZoneSettings {
  mode: ZoneMode;
  polygon: PolygonZone | null;
  updated_at: string | null;
  frame_width: number;
  frame_height: number;
  config_error: string | null;
}

export interface ZoneSettingsRequest {
  mode: ZoneMode;
  polygon: PolygonZone | null;
}
