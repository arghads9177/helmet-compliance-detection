import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';
import { TestBed } from '@angular/core/testing';

import { environment } from '../../../environments/environment';
import { ApiService } from './api.service';

describe('ApiService', () => {
  let service: ApiService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(ApiService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('fetches system status', () => {
    service.getStatus().subscribe((status) => {
      expect(status.person_count).toBe(2);
    });

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/status`);
    expect(req.request.method).toBe('GET');
    req.flush({
      camera_connected: true,
      camera_url: 'http://example.test/video',
      fps: 15,
      compliance_state: 'NO_VIOLATION',
      person_count: 2,
      helmet_count: 2,
      no_helmet_count: 0,
      total_violations: 0,
      last_violation_time: null,
      model_version: 'round1',
      frame_width: 640,
      frame_height: 480,
      zone_mode: 'full_camera',
      zone_name: null,
      persons_outside_zone: 0,
    });
  });

  it('fetches a page of events with limit/offset params', () => {
    service.getEvents(50, 0).subscribe((response) => {
      expect(response.events.length).toBe(0);
    });

    const req = httpMock.expectOne(
      (r) => r.url === `${environment.apiBaseUrl}/api/events`,
    );
    expect(req.request.params.get('limit')).toBe('50');
    expect(req.request.params.get('offset')).toBe('0');
    req.flush({ events: [], limit: 50, offset: 0 });
  });

  it('builds a snapshot URL from an event id', () => {
    expect(service.snapshotUrl('EVT0001')).toBe(
      `${environment.apiBaseUrl}/api/events/EVT0001/snapshot`,
    );
  });

  it('builds the MJPEG stream URL', () => {
    expect(service.streamUrl()).toBe(`${environment.apiBaseUrl}/api/stream`);
  });

  it('POSTs a camera_url body to /api/camera/connect', () => {
    service.connectCamera('http://192.168.1.10:8080/video').subscribe((response) => {
      expect(response.camera_connected).toBe(true);
    });

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/camera/connect`);
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ camera_url: 'http://192.168.1.10:8080/video' });
    req.flush({
      camera_url: 'http://192.168.1.10:8080/video',
      camera_connected: true,
      message: 'Connected',
    });
  });

  it('POSTs to /api/camera/disconnect', () => {
    service.disconnectCamera().subscribe((response) => {
      expect(response.camera_connected).toBe(false);
    });

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/camera/disconnect`);
    expect(req.request.method).toBe('POST');
    req.flush({ camera_connected: false, message: 'Disconnected' });
  });

  it('fetches zone settings', () => {
    service.getZoneSettings().subscribe((settings) => {
      expect(settings.mode).toBe('full_camera');
    });

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/settings/zone`);
    expect(req.request.method).toBe('GET');
    req.flush({
      mode: 'full_camera',
      polygon: null,
      updated_at: null,
      frame_width: 0,
      frame_height: 0,
      config_error: null,
    });
  });

  it('PUTs a zone settings body to /api/settings/zone', () => {
    const body = {
      mode: 'polygon' as const,
      polygon: { name: 'Zone 1', points: [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]] as [number, number][] },
    };

    service.saveZoneSettings(body).subscribe((settings) => {
      expect(settings.mode).toBe('polygon');
    });

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/settings/zone`);
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual(body);
    req.flush({
      mode: 'polygon',
      polygon: body.polygon,
      updated_at: '2026-08-13T09:00:00',
      frame_width: 640,
      frame_height: 480,
      config_error: null,
    });
  });
});
