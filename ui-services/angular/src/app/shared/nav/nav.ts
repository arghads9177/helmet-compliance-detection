import { DatePipe } from '@angular/common';
import { Component, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink, RouterLinkActive } from '@angular/router';
import { catchError, interval, of, startWith, switchMap } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { HealthResponse } from '../../core/models/health.model';

const CLOCK_TICK_MS = 1000;
const HEALTH_POLL_INTERVAL_MS = 10000;

@Component({
  selector: 'app-nav',
  imports: [RouterLink, RouterLinkActive, DatePipe],
  templateUrl: './nav.html',
})
export class Nav {
  private readonly api = inject(ApiService);

  readonly now = signal(new Date());
  readonly health = signal<HealthResponse | null>(null);
  readonly healthUnreachable = signal(false);

  constructor() {
    interval(CLOCK_TICK_MS)
      .pipe(startWith(0), takeUntilDestroyed())
      .subscribe(() => this.now.set(new Date()));

    interval(HEALTH_POLL_INTERVAL_MS)
      .pipe(
        startWith(0),
        switchMap(() =>
          this.api.getHealth().pipe(
            catchError(() => {
              this.healthUnreachable.set(true);
              return of(null);
            }),
          ),
        ),
        takeUntilDestroyed(),
      )
      .subscribe((health) => {
        if (health) {
          this.healthUnreachable.set(false);
          this.health.set(health);
        }
      });
  }

  /** Health dot color -- 'ok' requires both a reachable API and a loaded model, distinguishing
   * a healthy-but-modelless service (warn) from a fully unreachable one (error). */
  get healthState(): 'ok' | 'warn' | 'error' {
    const health = this.health();
    if (this.healthUnreachable() || !health) {
      return 'error';
    }
    return health.model_loaded ? 'ok' : 'warn';
  }

  get healthTooltip(): string {
    const health = this.health();
    if (this.healthUnreachable() || !health) {
      return 'API unreachable';
    }
    return `device: ${health.device} · model_loaded: ${health.model_loaded}`;
  }
}
