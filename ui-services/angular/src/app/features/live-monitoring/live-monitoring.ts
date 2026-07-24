import { DatePipe, DecimalPipe } from '@angular/common';
import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { StatusResponse } from '../../core/models/status.model';

const STATUS_POLL_INTERVAL_MS = 1000;

@Component({
  selector: 'app-live-monitoring',
  imports: [DatePipe, DecimalPipe],
  templateUrl: './live-monitoring.html',
})
export class LiveMonitoring {
  private readonly api = inject(ApiService);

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
        }
      });
  }

  get isViolationActive(): boolean {
    return this.status()?.compliance_state === 'VIOLATION_ACTIVE';
  }
}
