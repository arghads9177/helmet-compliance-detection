export interface Detection {
  class_name: string;
  confidence: number;
  box: number[];
}

export interface EventRecord {
  eventId: string;
  cameraId: string;
  eventType: string;
  detection: Detection[];
  timestamp: string;
  snapshot: string | null;
}

export interface EventListResponse {
  events: EventRecord[];
  limit: number;
  offset: number;
}
