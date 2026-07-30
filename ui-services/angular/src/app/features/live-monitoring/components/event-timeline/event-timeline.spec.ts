import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { EventTimeline } from './event-timeline';
import { environment } from '../../../../../environments/environment';

function eventAt(id: string, minutesAgo: number) {
  return {
    eventId: id,
    cameraId: 'CAM001',
    eventType: 'helmet_violation',
    detection: [{ class_name: 'no_helmet', confidence: 0.9, box: [0, 0, 1, 1] }],
    timestamp: new Date(Date.now() - minutesAgo * 60_000).toISOString(),
    snapshot: null,
  };
}

describe('EventTimeline', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [EventTimeline],
      providers: [provideHttpClient(), provideHttpClientTesting(), provideRouter([])],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('only plots ticks for events inside the selected time range', () => {
    const fixture = TestBed.createComponent(EventTimeline);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [eventAt('recent', 30), eventAt('old', 2 * 60)],
      limit: 200,
      offset: 0,
    });
    fixture.detectChanges();

    fixture.componentInstance.selectRange('1h');
    fixture.detectChanges();

    const ids = fixture.componentInstance.ticks().map((t) => t.event.eventId);
    expect(ids).toEqual(['recent']);
  });

  it('includes both events once the 6h range is selected', () => {
    const fixture = TestBed.createComponent(EventTimeline);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [eventAt('recent', 30), eventAt('old', 2 * 60)],
      limit: 200,
      offset: 0,
    });
    fixture.detectChanges();

    fixture.componentInstance.selectRange('6h');
    fixture.detectChanges();

    const ids = fixture.componentInstance.ticks().map((t) => t.event.eventId);
    expect(ids.sort()).toEqual(['old', 'recent']);
  });

  it('renders one tick element per event in range and links each to the event log', () => {
    const fixture = TestBed.createComponent(EventTimeline);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [eventAt('recent', 10)],
      limit: 200,
      offset: 0,
    });
    fixture.detectChanges();

    const tick: HTMLAnchorElement = fixture.nativeElement.querySelector('a[routerLink="/events"]');
    expect(tick).toBeTruthy();
  });

  it('shows a hover tooltip with the formatted time when a tick is hovered', () => {
    const fixture = TestBed.createComponent(EventTimeline);
    fixture.detectChanges();
    httpMock.expectOne((r) => r.url === `${environment.apiBaseUrl}/api/events`).flush({
      events: [eventAt('recent', 10)],
      limit: 200,
      offset: 0,
    });
    fixture.detectChanges();

    fixture.componentInstance.hoveredEventId.set('recent');
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toMatch(/\d{2}:\d{2}:\d{2}/);
  });
});
