import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { Sparkline } from '../sparkline/sparkline';

export type StatAccent = 'neutral' | 'ok' | 'danger' | 'brand';

const ACCENT_COLOR: Record<StatAccent, string> = {
  neutral: 'var(--color-chart-1)',
  ok: 'var(--color-ok-400)',
  danger: 'var(--color-danger-400)',
  brand: 'var(--color-brand-400)',
};

@Component({
  selector: 'app-stat-card',
  imports: [Sparkline],
  templateUrl: './stat-card.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class StatCard {
  readonly label = input.required<string>();
  readonly value = input.required<number | string>();
  readonly sparklineValues = input<number[]>([]);
  /** Change vs. the value N seconds ago; null hides the delta chip entirely (no data yet). */
  readonly delta = input<number | null>(null);
  readonly deltaLabel = input('vs 60s ago');
  readonly accent = input<StatAccent>('neutral');
  /** Which direction of change is favorable -- e.g. 'down' for a no-helmet count. */
  readonly deltaGoodDirection = input<'up' | 'down'>('up');
  /** Faint inset danger glow, e.g. when a danger-accented count is currently > 0. */
  readonly glow = input(false);

  readonly accentColor = computed(() => ACCENT_COLOR[this.accent()]);

  readonly glowClass = computed(() =>
    this.glow() ? 'shadow-[inset_0_0_24px_-6px_var(--color-danger-500)]' : '',
  );

  readonly deltaDirection = computed<'up' | 'down' | 'flat'>(() => {
    const delta = this.delta();
    if (delta === null || delta === 0) {
      return 'flat';
    }
    return delta > 0 ? 'up' : 'down';
  });

  readonly deltaIsGood = computed<boolean | null>(() => {
    const dir = this.deltaDirection();
    if (dir === 'flat') {
      return null;
    }
    return dir === this.deltaGoodDirection();
  });

  readonly deltaMagnitude = computed(() => {
    const delta = this.delta();
    return delta === null ? 0 : Math.abs(delta);
  });
}
