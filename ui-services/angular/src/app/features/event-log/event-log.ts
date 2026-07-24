import { DatePipe } from '@angular/common';
import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { interval, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { EventRecord } from '../../core/models/event.model';

const EVENTS_POLL_INTERVAL_MS = 5000;
const EVENTS_PAGE_SIZE = 50;

@Component({
  selector: 'app-event-log',
  imports: [DatePipe],
  templateUrl: './event-log.html',
})
export class EventLog {
  private readonly api = inject(ApiService);

  readonly events = signal<EventRecord[]>([]);
  readonly selectedEventId = signal<string | null>(null);

  constructor() {
    interval(EVENTS_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() => this.api.getEvents(EVENTS_PAGE_SIZE)),
        takeUntilDestroyed(),
      )
      .subscribe((response) => this.events.set(response.events));
  }

  viewSnapshot(eventId: string): void {
    this.selectedEventId.set(eventId);
  }

  closeSnapshot(): void {
    this.selectedEventId.set(null);
  }

  snapshotUrl(eventId: string): string {
    return this.api.snapshotUrl(eventId);
  }
}
