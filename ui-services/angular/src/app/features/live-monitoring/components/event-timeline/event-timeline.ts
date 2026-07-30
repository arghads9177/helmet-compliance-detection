import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../../../core/services/api.service';
import { EventRecord } from '../../../../core/models/event.model';

const EVENTS_POLL_INTERVAL_MS = 5000;
/** No server-side time-range filter exists, so a generous page is fetched once and the
 * selected range chip is applied client-side, same approach as the Event Log's filters. */
const EVENTS_FETCH_LIMIT = 200;
const NOW_TICK_INTERVAL_MS = 30_000;
const GRIDLINE_COUNT = 6;

export type TimelineRange = '1h' | '6h' | '12h' | '24h';

const RANGE_MS: Record<TimelineRange, number> = {
  '1h': 3_600_000,
  '6h': 6 * 3_600_000,
  '12h': 12 * 3_600_000,
  '24h': 24 * 3_600_000,
};

export interface TimelineTick {
  event: EventRecord;
  leftPercent: number;
}

@Component({
  selector: 'app-event-timeline',
  imports: [RouterLink],
  templateUrl: './event-timeline.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class EventTimeline {
  private readonly api = inject(ApiService);

  readonly ranges: TimelineRange[] = ['1h', '6h', '12h', '24h'];
  readonly selectedRange = signal<TimelineRange>('24h');
  readonly events = signal<EventRecord[]>([]);
  readonly hoveredEventId = signal<string | null>(null);
  private readonly nowMs = signal(Date.now());

  readonly windowStart = computed(() => this.nowMs() - RANGE_MS[this.selectedRange()]);

  readonly ticks = computed<TimelineTick[]>(() => {
    const start = this.windowStart();
    const end = this.nowMs();
    const span = end - start;
    return this.events()
      .map((event) => ({ event, t: new Date(event.timestamp).getTime() }))
      .filter(({ t }) => t >= start && t <= end)
      .map(({ event, t }) => ({ event, leftPercent: ((t - start) / span) * 100 }));
  });

  readonly gridlines = computed(() => {
    const start = this.windowStart();
    const end = this.nowMs();
    const step = (end - start) / GRIDLINE_COUNT;
    return Array.from({ length: GRIDLINE_COUNT + 1 }, (_, i) => new Date(start + i * step));
  });

  readonly hoveredTick = computed(
    () => this.ticks().find((tick) => tick.event.eventId === this.hoveredEventId()) ?? null,
  );

  constructor() {
    interval(EVENTS_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() => this.api.getEvents(EVENTS_FETCH_LIMIT)),
        catchError(() => of(null)),
        takeUntilDestroyed(),
      )
      .subscribe((response) => {
        if (response) {
          this.events.set(response.events);
        }
      });

    interval(NOW_TICK_INTERVAL_MS)
      .pipe(startWith(0), takeUntilDestroyed())
      .subscribe(() => this.nowMs.set(Date.now()));
  }

  selectRange(range: TimelineRange): void {
    this.selectedRange.set(range);
  }

  snapshotUrl(eventId: string): string {
    return this.api.snapshotUrl(eventId);
  }

  rangeButtonClasses(range: TimelineRange): string {
    return this.selectedRange() === range ? 'bg-surface-1 text-text' : 'text-text-dim';
  }

  formatTime(isoTimestamp: string): string {
    const date = new Date(isoTimestamp);
    return `${date.getHours().toString().padStart(2, '0')}:${date.getMinutes().toString().padStart(2, '0')}:${date.getSeconds().toString().padStart(2, '0')}`;
  }

  formatGridlineTime(date: Date): string {
    return `${date.getHours().toString().padStart(2, '0')}:${date.getMinutes().toString().padStart(2, '0')}`;
  }
}
