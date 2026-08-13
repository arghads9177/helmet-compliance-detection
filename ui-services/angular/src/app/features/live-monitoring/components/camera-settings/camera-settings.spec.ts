import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { CameraSettings } from './camera-settings';
import { environment } from '../../../../../environments/environment';
import { StatusResponse } from '../../../../core/models/status.model';

function statusWith(overrides: Partial<StatusResponse>): StatusResponse {
  return {
    camera_connected: false,
    camera_url: null,
    fps: 0,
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

describe('CameraSettings', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [CameraSettings],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  function create(status: StatusResponse | null = null) {
    const fixture = TestBed.createComponent(CameraSettings);
    fixture.componentRef.setInput('status', status);
    fixture.detectChanges();
    return fixture;
  }

  it('renders the popover closed by default', () => {
    const fixture = create();
    expect(fixture.nativeElement.querySelector('button').getAttribute('aria-expanded')).toBe(
      'false',
    );
    expect(fixture.nativeElement.querySelector('[role="dialog"]')).toBeNull();
  });

  it('opens on gear click and pre-fills the input from the current camera_url', () => {
    const fixture = create(statusWith({ camera_url: 'http://example.test/video' }));

    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('[role="dialog"]')).toBeTruthy();
    const input: HTMLInputElement = fixture.nativeElement.querySelector('#camera-url-input');
    expect(input.value).toBe('http://example.test/video');
  });

  it('updates the draft value as the user types', () => {
    const fixture = create();
    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    const input: HTMLInputElement = fixture.nativeElement.querySelector('#camera-url-input');
    input.value = 'http://192.168.1.10:8080/video';
    input.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    expect(fixture.componentInstance.urlDraft()).toBe('http://192.168.1.10:8080/video');
  });

  it('shows a local error and fires no request when Connect is clicked with a blank draft', () => {
    const fixture = create();
    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    const buttons: HTMLButtonElement[] = Array.from(fixture.nativeElement.querySelectorAll('button'));
    buttons.find((b) => b.textContent?.includes('Connect'))!.click();
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('Enter a camera URL first.');
    httpMock.expectNone(`${environment.apiBaseUrl}/api/camera/connect`);
  });

  it('POSTs to /api/camera/connect and clears submitting on a connected response', () => {
    const fixture = create();
    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    const input: HTMLInputElement = fixture.nativeElement.querySelector('#camera-url-input');
    input.value = 'http://192.168.1.10:8080/video';
    input.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    const buttons: HTMLButtonElement[] = Array.from(fixture.nativeElement.querySelectorAll('button'));
    buttons.find((b) => b.textContent?.includes('Connect'))!.click();
    fixture.detectChanges();

    expect(fixture.componentInstance.submitting()).toBe(true);

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/camera/connect`);
    expect(req.request.body).toEqual({ camera_url: 'http://192.168.1.10:8080/video' });
    req.flush({
      camera_url: 'http://192.168.1.10:8080/video',
      camera_connected: true,
      message: 'Connected',
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.submitting()).toBe(false);
    expect(fixture.componentInstance.errorMessage()).toBeNull();
  });

  it('sets errorMessage from the response when the connect attempt is still connecting', () => {
    const fixture = create();
    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    const input: HTMLInputElement = fixture.nativeElement.querySelector('#camera-url-input');
    input.value = 'http://192.168.1.10:8080/video';
    input.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    const buttons: HTMLButtonElement[] = Array.from(fixture.nativeElement.querySelectorAll('button'));
    buttons.find((b) => b.textContent?.includes('Connect'))!.click();

    httpMock.expectOne(`${environment.apiBaseUrl}/api/camera/connect`).flush({
      camera_url: 'http://192.168.1.10:8080/video',
      camera_connected: false,
      message: 'Still connecting — camera not responding yet',
    });
    fixture.detectChanges();

    expect(fixture.componentInstance.errorMessage()).toBe(
      'Still connecting — camera not responding yet',
    );
  });

  it('POSTs to /api/camera/disconnect when Disconnect is clicked', () => {
    const fixture = create(statusWith({ camera_connected: true }));
    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    const buttons: HTMLButtonElement[] = Array.from(fixture.nativeElement.querySelectorAll('button'));
    buttons.find((b) => b.textContent?.includes('Disconnect'))!.click();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/api/camera/disconnect`);
    req.flush({ camera_connected: false, message: 'Disconnected' });
    fixture.detectChanges();

    expect(fixture.componentInstance.submitting()).toBe(false);
  });
});
