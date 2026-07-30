import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { MetricsHistoryService } from '../../core/services/metrics-history.service';
import { StatusResponse } from '../../core/models/status.model';
import { StatCard } from '../../shared/ui/stat-card/stat-card';
import { ActivityRail } from './components/activity-rail/activity-rail';
import { EventTimeline } from './components/event-timeline/event-timeline';
import { VideoPanel } from './components/video-panel/video-panel';

const STATUS_POLL_INTERVAL_MS = 1000;

@Component({
  selector: 'app-live-monitoring',
  imports: [StatCard, VideoPanel, ActivityRail, EventTimeline],
  providers: [MetricsHistoryService],
  templateUrl: './live-monitoring.html',
})
export class LiveMonitoring {
  private readonly api = inject(ApiService);
  readonly metrics = inject(MetricsHistoryService);

  readonly streamUrl = this.api.streamUrl();
  readonly status = signal<StatusResponse | null>(null);
  readonly statusUnreachable = signal(false);

  constructor() {
    interval(STATUS_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() =>
          this.api.getStatus().pipe(
            catchError(() => {
              this.statusUnreachable.set(true);
              return of(null);
            }),
          ),
        ),
        takeUntilDestroyed(),
      )
      .subscribe((status) => {
        if (status) {
          this.statusUnreachable.set(false);
          this.status.set(status);
          this.metrics.record(status);
        }
      });
  }

  get isViolationActive(): boolean {
    return this.status()?.compliance_state === 'VIOLATION_ACTIVE';
  }

  /** Per-frame presence/compliance for the stream overlay badge -- distinct from
   * `compliance_state`, which is FR-4/5/6's debounced *event* state and stays
   * VIOLATION_ACTIVE through grace-period clear frames. This reflects what the current
   * frame's detections actually show, including "nobody in view" as its own state,
   * rather than folding it into the same bucket as "person present, helmet on". */
  get cameraDisplayState(): 'no_person' | 'compliant' | 'violation' {
    const s = this.status();
    if (!s || s.person_count === 0) {
      return 'no_person';
    }
    return s.no_helmet_count > 0 ? 'violation' : 'compliant';
  }
}
