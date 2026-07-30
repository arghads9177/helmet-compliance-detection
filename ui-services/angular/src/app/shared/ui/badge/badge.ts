import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

export type BadgeVariant = 'ok' | 'warn' | 'danger' | 'neutral' | 'live';

/** Full literal class strings (not string-concatenated) so Tailwind's content scanner picks
 * them up -- dynamic `${}` class names would be invisible to the JIT compiler. */
const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  ok: 'bg-ok-500/15 text-ok-400',
  warn: 'bg-warn-500/15 text-warn-400',
  danger: 'bg-danger-500/15 text-danger-400',
  neutral: 'bg-surface-2 text-text-dim',
  live: 'bg-brand-500/15 text-brand-400',
};

const DOT_CLASSES: Record<BadgeVariant, string> = {
  ok: 'bg-ok-500',
  warn: 'bg-warn-500',
  danger: 'bg-danger-500',
  neutral: 'bg-text-mute',
  live: 'bg-brand-400',
};

@Component({
  selector: 'app-badge',
  templateUrl: './badge.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Badge {
  readonly variant = input<BadgeVariant>('neutral');

  readonly variantClasses = computed(() => VARIANT_CLASSES[this.variant()]);
  readonly dotClasses = computed(() => DOT_CLASSES[this.variant()]);
}
