export interface StatusResponse {
  camera_connected: boolean;
  camera_url: string | null;
  fps: number;
  compliance_state: string;
  person_count: number;
  helmet_count: number;
  no_helmet_count: number;
  total_violations: number;
  last_violation_time: string | null;
  model_version: string;
  frame_width: number;
  frame_height: number;
  zone_mode: string;
  zone_name: string | null;
  persons_outside_zone: number;
}
