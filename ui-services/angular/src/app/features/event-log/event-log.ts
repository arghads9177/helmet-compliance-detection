import { DatePipe } from '@angular/common';
import { Component, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { EventRecord } from '../../core/models/event.model';
import { RelativeTimePipe } from '../../core/pipes/relative-time.pipe';
import { EmptyState } from '../../shared/ui/empty-state/empty-state';
import { PillSelect, PillSelectOption } from '../../shared/ui/pill-select/pill-select';
import { EventModal } from './components/event-modal/event-modal';

const EVENTS_POLL_INTERVAL_MS = 5000;
const EVENTS_PAGE_SIZE = 50;
const VIOLATION_EVENT_TYPE = 'helmet_violation';

type TimeRangeFilter = 'all' | '1h' | '6h' | '24h';

const TIME_RANGE_MS: Record<Exclude<TimeRangeFilter, 'all'>, number> = {
  '1h': 3_600_000,
  '6h': 6 * 3_600_000,
  '24h': 24 * 3_600_000,
};

@Component({
  selector: 'app-event-log',
  imports: [DatePipe, RelativeTimePipe, EmptyState, PillSelect, EventModal],
  templateUrl: './event-log.html',
})
export class EventLog {
  private readonly api = inject(ApiService);
  private triggerElement: HTMLElement | null = null;

  readonly events = signal<EventRecord[]>([]);
  readonly selectedEventId = signal<string | null>(null);
  /** Currently deployed model version, for the modal's caveated "Model (current)" field. */
  readonly modelVersion = signal<string | null>(null);

  readonly searchTerm = signal('');
  readonly typeFilter = signal('all');
  readonly timeRangeFilter = signal<TimeRangeFilter>('all');

  readonly typeOptions: PillSelectOption[] = [
    { label: 'All types', value: 'all' },
    { label: 'Violations', value: VIOLATION_EVENT_TYPE },
  ];
  readonly rangeOptions: PillSelectOption[] = [
    { label: 'All time', value: 'all' },
    { label: 'Last 1h', value: '1h' },
    { label: 'Last 6h', value: '6h' },
    { label: 'Last 24h', value: '24h' },
  ];

  readonly filteredEvents = computed(() => {
    const type = this.typeFilter();
    const range = this.timeRangeFilter() as TimeRangeFilter;
    const search = this.searchTerm().trim().toLowerCase();
    const now = Date.now();

    return this.events().filter((event) => {
      if (type !== 'all' && event.eventType !== type) {
        return false;
      }
      if (range !== 'all' && now - new Date(event.timestamp).getTime() > TIME_RANGE_MS[range]) {
        return false;
      }
      if (search) {
        const haystack = `${event.eventId} ${event.eventType} ${event.cameraId}`.toLowerCase();
        if (!haystack.includes(search)) {
          return false;
        }
      }
      return true;
    });
  });

  readonly selectedEvent = computed(() => {
    const id = this.selectedEventId();
    return id ? (this.events().find((event) => event.eventId === id) ?? null) : null;
  });

  private readonly selectedIndex = computed(() => {
    const id = this.selectedEventId();
    return id ? this.filteredEvents().findIndex((event) => event.eventId === id) : -1;
  });

  readonly hasPrevious = computed(() => this.selectedIndex() > 0);
  readonly hasNext = computed(() => {
    const idx = this.selectedIndex();
    return idx >= 0 && idx < this.filteredEvents().length - 1;
  });

  constructor() {
    interval(EVENTS_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() => this.api.getEvents(EVENTS_PAGE_SIZE)),
        takeUntilDestroyed(),
      )
      .subscribe((response) => this.events.set(response.events));

    this.api
      .getHealth()
      .pipe(
        catchError(() => of(null)),
        takeUntilDestroyed(),
      )
      .subscribe((health) => {
        if (health) {
          this.modelVersion.set(health.model_version);
        }
      });
  }

  viewSnapshot(eventId: string, trigger: HTMLElement): void {
    this.triggerElement = trigger;
    this.selectedEventId.set(eventId);
  }

  closeSnapshot(): void {
    this.selectedEventId.set(null);
    this.triggerElement?.focus();
    this.triggerElement = null;
  }

  stepToPrevious(): void {
    const idx = this.selectedIndex();
    if (idx > 0) {
      this.selectedEventId.set(this.filteredEvents()[idx - 1].eventId);
    }
  }

  stepToNext(): void {
    const idx = this.selectedIndex();
    const events = this.filteredEvents();
    if (idx >= 0 && idx < events.length - 1) {
      this.selectedEventId.set(events[idx + 1].eventId);
    }
  }

  snapshotUrl(eventId: string): string {
    return this.api.snapshotUrl(eventId);
  }

  isViolation(event: EventRecord): boolean {
    return event.eventType === VIOLATION_EVENT_TYPE;
  }

  severityDotClasses(event: EventRecord): string {
    return this.isViolation(event) ? 'bg-danger-500' : 'bg-text-mute';
  }

  detectionSummary(event: EventRecord): { className: string; count: number }[] {
    const counts = new Map<string, number>();
    for (const detection of event.detection) {
      counts.set(detection.class_name, (counts.get(detection.class_name) ?? 0) + 1);
    }
    return Array.from(counts.entries()).map(([className, count]) => ({ className, count }));
  }
}
