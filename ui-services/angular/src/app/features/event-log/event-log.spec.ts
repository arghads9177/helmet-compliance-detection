import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { environment } from '../../../environments/environment';
import { EventLog } from './event-log';

const sampleEvent = {
  eventId: 'EVT0001',
  cameraId: 'CAM001',
  eventType: 'HelmetViolation',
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

  it('renders an empty state when there are no events', () => {
    const fixture = TestBed.createComponent(EventLog);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [],
      limit: 50,
      offset: 0,
    });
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
    fixture.detectChanges();

    const rows = fixture.nativeElement.querySelectorAll('tbody tr');
    expect(rows.length).toBe(1);
    expect(rows[0].textContent).toContain('HelmetViolation');

    const viewBtn: HTMLButtonElement = fixture.nativeElement.querySelector('button');
    viewBtn.click();
    fixture.detectChanges();

    const modalImg: HTMLImageElement = fixture.nativeElement.querySelector(
      'img[alt="Evidence snapshot for EVT0001"]',
    );
    expect(modalImg.src).toBe(`${environment.apiBaseUrl}/api/events/EVT0001/snapshot`);
  });
});
