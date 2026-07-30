import { DatePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../../../core/services/api.service';
import { EventRecord } from '../../../../core/models/event.model';
import { StatusResponse } from '../../../../core/models/status.model';
import { RelativeTimePipe } from '../../../../core/pipes/relative-time.pipe';
import { Card } from '../../../../shared/ui/card/card';
import { EmptyState } from '../../../../shared/ui/empty-state/empty-state';
import { PillSelect, PillSelectOption } from '../../../../shared/ui/pill-select/pill-select';

const EVENTS_POLL_INTERVAL_MS = 5000;
const RAIL_ROW_LIMIT = 8;
const NEW_ROW_HIGHLIGHT_MS = 1500;
const VIOLATION_EVENT_TYPE = 'helmet_violation';

@Component({
  selector: 'app-activity-rail',
  imports: [DatePipe, RouterLink, RelativeTimePipe, Card, PillSelect, EmptyState],
  templateUrl: './activity-rail.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ActivityRail {
  private readonly api = inject(ApiService);

  readonly status = input<StatusResponse | null>(null);

  readonly typeOptions: PillSelectOption[] = [
    { label: 'All', value: 'all' },
    { label: 'Violations', value: VIOLATION_EVENT_TYPE },
  ];
  readonly typeFilter = signal('all');

  readonly events = signal<EventRecord[]>([]);
  readonly highlightedId = signal<string | null>(null);
  readonly device = signal<string | null>(null);

  private readonly sessionStartMs = Date.now();
  readonly uptimeSeconds = signal(0);

  readonly filteredEvents = computed(() => {
    const filter = this.typeFilter();
    const events = this.events();
    return filter === 'all' ? events : events.filter((event) => event.eventType === filter);
  });

  constructor() {
    this.api
      .getHealth()
      .pipe(
        catchError(() => of(null)),
        takeUntilDestroyed(),
      )
      .subscribe((health) => {
        if (health) {
          this.device.set(health.device);
        }
      });

    interval(EVENTS_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() => this.api.getEvents(RAIL_ROW_LIMIT)),
        catchError(() => of(null)),
        takeUntilDestroyed(),
      )
      .subscribe((response) => {
        if (!response) {
          return;
        }
        const previousTopId = this.events()[0]?.eventId;
        this.events.set(response.events);
        const newTop = response.events[0];
        if (newTop && newTop.eventId !== previousTopId) {
          this.highlightedId.set(newTop.eventId);
          setTimeout(() => this.highlightedId.set(null), NEW_ROW_HIGHLIGHT_MS);
        }
      });

    interval(1000)
      .pipe(startWith(0), takeUntilDestroyed())
      .subscribe(() => this.uptimeSeconds.set(Math.floor((Date.now() - this.sessionStartMs) / 1000)));
  }

  snapshotUrl(eventId: string): string {
    return this.api.snapshotUrl(eventId);
  }

  isViolation(event: EventRecord): boolean {
    return event.eventType === VIOLATION_EVENT_TYPE;
  }

  eventTitle(event: EventRecord): string {
    return this.isViolation(event) ? 'Helmet Violation' : event.eventType;
  }

  categoryLabel(event: EventRecord): string {
    return this.isViolation(event) ? 'Alert' : event.eventType;
  }

  /** Full literal class strings (not concatenated at runtime) so Tailwind's content scanner
   * can see them -- combined with the row's static base classes via a single [class] binding. */
  rowClasses(event: EventRecord): string {
    const severity = this.isViolation(event) ? 'border-danger-500 bg-danger-500/5' : 'border-transparent';
    const highlight = this.highlightedId() === event.eventId ? 'bg-brand-500/10' : '';
    return `${severity} ${highlight}`;
  }

  categoryTagClasses(event: EventRecord): string {
    return this.isViolation(event) ? 'bg-danger-500/15 text-danger-400' : 'bg-surface-2 text-text-dim';
  }

  get formattedUptime(): string {
    const total = this.uptimeSeconds();
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    return `${h}h ${m}m ${s}s`;
  }
}
