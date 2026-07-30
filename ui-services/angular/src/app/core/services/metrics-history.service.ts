import { Injectable, computed, signal } from '@angular/core';

import { StatusResponse } from '../models/status.model';

const HISTORY_CAPACITY = 120;
/** ~60s of lookback at the 1Hz status poll this service is fed from. */
const DELTA_LOOKBACK_SAMPLES = 60;

export interface MetricsSample {
  t: number;
  persons: number;
  helmet: number;
  noHelmet: number;
  fps: number;
  totalViolations: number;
}

type SampleKey = 'persons' | 'helmet' | 'noHelmet' | 'totalViolations';

/** Component-scoped (not providedIn: 'root') so its ring buffer and any pending work is torn
 * down with the view that feeds it, instead of accumulating for the app's whole lifetime. */
@Injectable()
export class MetricsHistoryService {
  private readonly history = signal<MetricsSample[]>([]);

  readonly personsSeries = computed(() => this.history().map((s) => s.persons));
  readonly helmetSeries = computed(() => this.history().map((s) => s.helmet));
  readonly noHelmetSeries = computed(() => this.history().map((s) => s.noHelmet));
  readonly fpsSeries = computed(() => this.history().map((s) => s.fps));

  readonly personsDelta = computed(() => this.deltaFor('persons'));
  readonly helmetDelta = computed(() => this.deltaFor('helmet'));
  readonly noHelmetDelta = computed(() => this.deltaFor('noHelmet'));
  readonly totalViolationsSeries = computed(() => this.history().map((s) => s.totalViolations));
  readonly totalViolationsDelta = computed(() => this.deltaFor('totalViolations'));

  record(status: StatusResponse): void {
    const sample: MetricsSample = {
      t: Date.now(),
      persons: status.person_count,
      helmet: status.helmet_count,
      noHelmet: status.no_helmet_count,
      fps: status.fps,
      totalViolations: status.total_violations,
    };
    this.history.update((samples) => {
      const next = [...samples, sample];
      return next.length > HISTORY_CAPACITY ? next.slice(next.length - HISTORY_CAPACITY) : next;
    });
  }

  private deltaFor(key: SampleKey): number | null {
    const samples = this.history();
    if (samples.length === 0) {
      return null;
    }
    const latest = samples[samples.length - 1][key];
    const lookbackIndex = Math.max(0, samples.length - 1 - DELTA_LOOKBACK_SAMPLES);
    const reference = samples[lookbackIndex][key];
    return latest - reference;
  }
}
