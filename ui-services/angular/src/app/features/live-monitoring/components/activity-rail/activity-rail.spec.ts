import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed, fakeAsync, tick } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { ActivityRail } from './activity-rail';
import { environment } from '../../../../../environments/environment';

const sampleEvent = {
  eventId: 'EVT0001',
  cameraId: 'CAM001',
  eventType: 'helmet_violation',
  detection: [{ class_name: 'no_helmet', confidence: 0.91, box: [1, 2, 3, 4] }],
  timestamp: new Date().toISOString(),
  snapshot: 'outputs/inference/images/EVT0001.jpg',
};

describe('ActivityRail', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ActivityRail],
      providers: [provideHttpClient(), provideHttpClientTesting(), provideRouter([])],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  function flushInitialRequests(events: unknown[] = []) {
    httpMock.expectOne(`${environment.apiBaseUrl}/api/health`).flush({
      status: 'ok',
      model_loaded: true,
      model_version: 'round1',
      device: 'cpu',
    });
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events,
      limit: 8,
      offset: 0,
    });
  }

  it('shows the empty state when there are no events', () => {
    const fixture = TestBed.createComponent(ActivityRail);
    fixture.detectChanges();
    flushInitialRequests([]);
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('No activity recorded');
  });

  it('renders a row per event with its title, category tag, and relative time', () => {
    const fixture = TestBed.createComponent(ActivityRail);
    fixture.detectChanges();
    flushInitialRequests([sampleEvent]);
    fixture.detectChanges();

    const row = fixture.nativeElement.querySelector('li');
    expect(row.textContent).toContain('Helmet Violation');
    expect(row.textContent).toContain('Alert');
    expect(row.textContent).toContain('Camera 01');
  });

  it('shows device and model version in the System card', () => {
    const fixture = TestBed.createComponent(ActivityRail);
    fixture.detectChanges();
    fixture.componentRef.setInput('status', {
      camera_connected: true,
      camera_url: 'http://example.test/video',
      fps: 10,
      compliance_state: 'NO_VIOLATION',
      person_count: 0,
      helmet_count: 0,
      no_helmet_count: 0,
      total_violations: 0,
      last_violation_time: null,
      model_version: 'round2',
    });
    flushInitialRequests([]);
    fixture.detectChanges();

    const text = fixture.nativeElement.textContent;
    expect(text).toContain('round2');
    expect(text).toContain('cpu');
  });

  it('filters rows by type via the pill-select', () => {
    const fixture = TestBed.createComponent(ActivityRail);
    fixture.detectChanges();
    flushInitialRequests([sampleEvent]);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelectorAll('li').length).toBe(1);

    fixture.componentInstance.typeFilter.set('other-type');
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelectorAll('li').length).toBe(0);
  });

  it('briefly highlights a newly arrived row at the top of the feed', fakeAsync(() => {
    const fixture = TestBed.createComponent(ActivityRail);
    fixture.detectChanges();
    flushInitialRequests([]);
    fixture.detectChanges();

    tick(5000);
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [sampleEvent],
      limit: 8,
      offset: 0,
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.highlightedId()).toBe('EVT0001');

    tick(1500);
    expect(fixture.componentInstance.highlightedId()).toBeNull();

    fixture.destroy();
  }));
});
