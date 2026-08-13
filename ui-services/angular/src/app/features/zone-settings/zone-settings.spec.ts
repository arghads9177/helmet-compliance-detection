import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { environment } from '../../../environments/environment';
import { ZoneSettings } from './zone-settings';

describe('ZoneSettings', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ZoneSettings],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  function create() {
    const fixture = TestBed.createComponent(ZoneSettings);
    fixture.detectChanges();
    return fixture;
  }

  function flushInitialGet(overrides: Record<string, unknown> = {}) {
    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/settings/zone`);
    req.flush({
      mode: 'full_camera',
      polygon: null,
      updated_at: null,
      frame_width: 640,
      frame_height: 480,
      config_error: null,
      ...overrides,
    });
  }

  it('loads settings from GET /api/settings/zone on init', () => {
    const fixture = create();
    flushInitialGet({
      mode: 'polygon',
      polygon: { name: 'Zone 1', points: [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]] },
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.loading()).toBe(false);
    expect(fixture.componentInstance.mode()).toBe('polygon');
    expect(fixture.componentInstance.draftPoints()).toEqual([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]]);
  });

  it('preserves the draft when switching mode away and back', () => {
    const fixture = create();
    flushInitialGet({
      mode: 'polygon',
      polygon: { name: 'Zone 1', points: [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]] },
    });
    fixture.detectChanges();

    fixture.componentInstance.selectMode('full_camera');
    fixture.detectChanges();
    expect(fixture.componentInstance.draftPoints()).toEqual([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]]);

    fixture.componentInstance.selectMode('polygon');
    fixture.detectChanges();
    expect(fixture.componentInstance.draftPoints()).toEqual([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]]);
  });

  it('PUTs the mode and draft polygon on Save', () => {
    const fixture = create();
    flushInitialGet();
    fixture.detectChanges();

    fixture.componentInstance.selectMode('polygon');
    fixture.componentInstance.draftPoints.set([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]]);
    fixture.detectChanges();

    fixture.componentInstance.save();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/settings/zone`);
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual({
      mode: 'polygon',
      polygon: { name: 'Zone 1', points: [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]] },
    });
    req.flush({
      mode: 'polygon',
      polygon: { name: 'Zone 1', points: [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]] },
      updated_at: '2026-08-13T09:00:00',
      frame_width: 640,
      frame_height: 480,
      config_error: null,
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.saving()).toBe(false);
    expect(fixture.componentInstance.dirty()).toBe(false);
  });

  it('fires no request and surfaces a client-side error for an invalid draft polygon', () => {
    const fixture = create();
    flushInitialGet();
    fixture.detectChanges();

    fixture.componentInstance.selectMode('polygon');
    fixture.componentInstance.draftPoints.set([[0.1, 0.1], [0.2, 0.2]]); // only 2 points
    fixture.detectChanges();

    fixture.componentInstance.save();

    httpMock.expectNone((r) => r.method === 'PUT');
    expect(fixture.componentInstance.errors()).toEqual([
      'Please select at least 3 points to create a valid polygon.',
    ]);
  });

  it('surfaces a server 422 message in errors', () => {
    const fixture = create();
    flushInitialGet();
    fixture.detectChanges();

    fixture.componentInstance.selectMode('polygon');
    fixture.componentInstance.draftPoints.set([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]]);
    fixture.detectChanges();

    fixture.componentInstance.save();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/settings/zone`);
    req.flush(
      { detail: 'Invalid polygon. Please select a non-self-intersecting zone.' },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    fixture.detectChanges();

    expect(fixture.componentInstance.errors()).toEqual([
      'Invalid polygon. Please select a non-self-intersecting zone.',
    ]);
    expect(fixture.componentInstance.saving()).toBe(false);
  });
});
