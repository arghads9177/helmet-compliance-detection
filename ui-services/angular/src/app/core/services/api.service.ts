import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

import { environment } from '../../../environments/environment';
import { CameraConnectResponse, CameraDisconnectResponse } from '../models/camera.model';
import { EventListResponse, EventRecord } from '../models/event.model';
import { HealthResponse } from '../models/health.model';
import { StatusResponse } from '../models/status.model';
import { ZoneSettings, ZoneSettingsRequest } from '../models/zone.model';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = environment.apiBaseUrl;

  getStatus(): Observable<StatusResponse> {
    return this.http.get<StatusResponse>(`${this.baseUrl}/api/status`);
  }

  getEvents(limit: number, offset = 0): Observable<EventListResponse> {
    return this.http.get<EventListResponse>(`${this.baseUrl}/api/events`, {
      params: { limit, offset },
    });
  }

  getEvent(eventId: string): Observable<EventRecord> {
    return this.http.get<EventRecord>(`${this.baseUrl}/api/events/${eventId}`);
  }

  snapshotUrl(eventId: string): string {
    return `${this.baseUrl}/api/events/${eventId}/snapshot`;
  }

  streamUrl(): string {
    return `${this.baseUrl}/api/stream`;
  }

  getHealth(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.baseUrl}/api/health`);
  }

  connectCamera(cameraUrl: string): Observable<CameraConnectResponse> {
    return this.http.post<CameraConnectResponse>(`${this.baseUrl}/api/camera/connect`, {
      camera_url: cameraUrl,
    });
  }

  disconnectCamera(): Observable<CameraDisconnectResponse> {
    return this.http.post<CameraDisconnectResponse>(`${this.baseUrl}/api/camera/disconnect`, {});
  }

  getZoneSettings(): Observable<ZoneSettings> {
    return this.http.get<ZoneSettings>(`${this.baseUrl}/api/settings/zone`);
  }

  saveZoneSettings(settings: ZoneSettingsRequest): Observable<ZoneSettings> {
    return this.http.put<ZoneSettings>(`${this.baseUrl}/api/settings/zone`, settings);
  }
}
