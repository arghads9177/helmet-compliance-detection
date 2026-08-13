import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideRouter } from '@angular/router';
import { TestBed } from '@angular/core/testing';

import { VideoPanel } from './video-panel';
import { StatusResponse } from '../../../../core/models/status.model';

function statusWith(overrides: Partial<StatusResponse>): StatusResponse {
  return {
    camera_connected: true,
    camera_url: 'http://example.test/video',
    fps: 12,
    compliance_state: 'NO_VIOLATION',
    person_count: 0,
    helmet_count: 0,
    no_helmet_count: 0,
    total_violations: 0,
    last_violation_time: null,
    model_version: 'round1',
    frame_width: 640,
    frame_height: 480,
    zone_mode: 'full_camera',
    zone_name: null,
    persons_outside_zone: 0,
    ...overrides,
  };
}

describe('VideoPanel', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [VideoPanel],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('renders the camera source settings gear button', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('cameraDisplayState', 'no_person');
    fixture.detectChanges();

    expect(
      fixture.nativeElement.querySelector('[aria-label="Camera source settings"]'),
    ).toBeTruthy();
  });

  it('points the feed image at the given stream URL with the expected alt text', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('cameraDisplayState', 'no_person');
    fixture.detectChanges();

    const img: HTMLImageElement = fixture.nativeElement.querySelector(
      'img[alt="Live annotated camera feed"]',
    );
    expect(img.src).toBe('http://example.test/api/stream');
  });

  it('shows no role="alert" bar when there is no active violation', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('cameraDisplayState', 'compliant');
    fixture.componentRef.setInput('isViolationActive', false);
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('[role="alert"]')).toBeNull();
  });

  it('shows the violation alert bar with time and a View evidence link when active', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('status', statusWith({ last_violation_time: '2026-07-24T14:10:25' }));
    fixture.componentRef.setInput('cameraDisplayState', 'violation');
    fixture.componentRef.setInput('isViolationActive', true);
    fixture.detectChanges();

    const banner = fixture.nativeElement.querySelector('[role="alert"]');
    expect(banner).toBeTruthy();
    expect(banner.textContent).toContain('Helmet Violation Detected');
    expect(banner.querySelector('a[routerLink="/events"]')).toBeTruthy();
  });

  it('applies the pulse-glow class to the panel only while a violation is active', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('cameraDisplayState', 'violation');
    fixture.componentRef.setInput('isViolationActive', true);
    fixture.detectChanges();

    expect(fixture.nativeElement.firstElementChild.className).toContain('animate-pulse-glow');
  });

  it('shows the Full Camera View detection area label by default', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput('status', statusWith({ zone_mode: 'full_camera' }));
    fixture.componentRef.setInput('cameraDisplayState', 'no_person');
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('Detection Area: Full Camera View');
  });

  it('shows the zone name in the detection area label when in polygon mode', () => {
    const fixture = TestBed.createComponent(VideoPanel);
    fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
    fixture.componentRef.setInput(
      'status',
      statusWith({ zone_mode: 'polygon', zone_name: 'Loading Dock' }),
    );
    fixture.componentRef.setInput('cameraDisplayState', 'no_person');
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('Detection Area: Loading Dock');
  });
});
