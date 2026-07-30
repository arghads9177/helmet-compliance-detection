import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { environment } from '../../../environments/environment';
import { EventLog } from './event-log';

const sampleEvent = {
  eventId: 'EVT0001',
  cameraId: 'CAM001',
  eventType: 'helmet_violation',
  detection: [{ class_name: 'no_helmet', confidence: 0.91, box: [1, 2, 3, 4] }],
  timestamp: '2026-07-24T14:10:25',
  snapshot: 'outputs/inference/images/EVT0001.jpg',
};

describe('EventLog', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [EventLog],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  function flushHealth(): void {
    httpMock.expectOne(`${environment.apiBaseUrl}/api/health`).flush({
      status: 'ok',
      model_loaded: true,
      model_version: 'round1',
      device: 'cpu',
    });
  }

  it('renders an empty state when there are no events', () => {
    const fixture = TestBed.createComponent(EventLog);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [],
      limit: 50,
      offset: 0,
    });
    flushHealth();
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('No violations recorded yet');
  });

  it('renders a row per event and opens the snapshot modal on View', () => {
    const fixture = TestBed.createComponent(EventLog);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [sampleEvent],
      limit: 50,
      offset: 0,
    });
    flushHealth();
    fixture.detectChanges();

    const rows = fixture.nativeElement.querySelectorAll('tbody tr');
    expect(rows.length).toBe(1);
    expect(rows[0].textContent).toContain('helmet_violation');

    const viewBtn: HTMLButtonElement = fixture.nativeElement.querySelector('button[aria-label="View evidence"]');
    viewBtn.click();
    fixture.detectChanges();

    const modalImg: HTMLImageElement = fixture.nativeElement.querySelector(
      'img[alt="Evidence snapshot for EVT0001"]',
    );
    expect(modalImg.src).toBe(`${environment.apiBaseUrl}/api/events/EVT0001/snapshot`);
  });

  it('shows a class chip with count instead of a bare detection count', () => {
    const fixture = TestBed.createComponent(EventLog);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [
        {
          ...sampleEvent,
          detection: [
            { class_name: 'no_helmet', confidence: 0.91, box: [1, 2, 3, 4] },
            { class_name: 'no_helmet', confidence: 0.87, box: [5, 6, 7, 8] },
          ],
        },
      ],
      limit: 50,
      offset: 0,
    });
    flushHealth();
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('no_helmet ×2');
  });

  it('filters rows by search term across event id, type, and camera', () => {
    const fixture = TestBed.createComponent(EventLog);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [sampleEvent],
      limit: 50,
      offset: 0,
    });
    flushHealth();
    fixture.detectChanges();

    fixture.componentInstance.searchTerm.set('nonexistent');
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelectorAll('tbody tr').length).toBe(0);

    fixture.componentInstance.searchTerm.set('EVT0001');
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelectorAll('tbody tr').length).toBe(1);
  });
});
