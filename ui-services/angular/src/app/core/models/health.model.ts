export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
  device: string;
}
