import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed, fakeAsync, tick } from '@angular/core/testing';

import { environment } from '../../../environments/environment';
import { LiveMonitoring } from './live-monitoring';

describe('LiveMonitoring', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LiveMonitoring],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('points the live feed image at /api/stream', () => {
    const fixture = TestBed.createComponent(LiveMonitoring);
    fixture.detectChanges();
    httpMock.expectOne(`${environment.apiBaseUrl}/api/status`).flush({
      camera_connected: true,
      fps: 12,
      compliance_state: 'NO_VIOLATION',
      person_count: 1,
      helmet_count: 1,
      no_helmet_count: 0,
      total_violations: 0,
      last_violation_time: null,
      model_version: 'round1',
    });

    const img: HTMLImageElement = fixture.nativeElement.querySelector(
      'img[alt="Live annotated camera feed"]',
    );
    expect(img.src).toBe(`${environment.apiBaseUrl}/api/stream`);
  });

  it('shows the violation alert banner when compliance_state is VIOLATION_ACTIVE', fakeAsync(() => {
    const fixture = TestBed.createComponent(LiveMonitoring);
    fixture.detectChanges();
    httpMock.expectOne(`${environment.apiBaseUrl}/api/status`).flush({
      camera_connected: true,
      fps: 12,
      compliance_state: 'VIOLATION_ACTIVE',
      person_count: 1,
      helmet_count: 0,
      no_helmet_count: 1,
      total_violations: 1,
      last_violation_time: '2026-07-24T14:10:25',
      model_version: 'round1',
    });
    fixture.detectChanges();

    const banner = fixture.nativeElement.querySelector('[role="alert"]');
    expect(banner).toBeTruthy();
    expect(banner.textContent).toContain('Helmet Violation Detected');

    tick(1000);
    httpMock.expectOne(`${environment.apiBaseUrl}/api/status`).flush({
      camera_connected: true,
      fps: 12,
      compliance_state: 'VIOLATION_ACTIVE',
      person_count: 1,
      helmet_count: 0,
      no_helmet_count: 1,
      total_violations: 1,
      last_violation_time: '2026-07-24T14:10:25',
      model_version: 'round1',
    });
    fixture.destroy();
  }));

  it('shows "No Person Detected" when person_count is 0, even if a stray box lingers', () => {
    const fixture = TestBed.createComponent(LiveMonitoring);
    fixture.detectChanges();
    httpMock.expectOne(`${environment.apiBaseUrl}/api/status`).flush({
      camera_connected: true,
      fps: 12,
      compliance_state: 'NO_VIOLATION',
      person_count: 0,
      helmet_count: 0,
      no_helmet_count: 0,
      total_violations: 0,
      last_violation_time: null,
      model_version: 'round1',
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.cameraDisplayState).toBe('no_person');
    expect(fixture.nativeElement.textContent).toContain('No Person Detected');
  });

  it('shows "Helmet Detected" when a person is present and compliant', () => {
    const fixture = TestBed.createComponent(LiveMonitoring);
    fixture.detectChanges();
    httpMock.expectOne(`${environment.apiBaseUrl}/api/status`).flush({
      camera_connected: true,
      fps: 12,
      compliance_state: 'NO_VIOLATION',
      person_count: 1,
      helmet_count: 1,
      no_helmet_count: 0,
      total_violations: 0,
      last_violation_time: null,
      model_version: 'round1',
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.cameraDisplayState).toBe('compliant');
    expect(fixture.nativeElement.textContent).toContain('Helmet Detected');
  });
});
