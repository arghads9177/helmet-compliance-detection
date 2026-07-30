import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

let nextId = 0;

@Component({
  selector: 'app-sparkline',
  templateUrl: './sparkline.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Sparkline {
  readonly values = input<number[]>([]);
  readonly color = input('var(--color-chart-1)');
  readonly width = input(72);
  readonly height = input(28);

  readonly gradientId = `spark-gradient-${nextId++}`;

  readonly points = computed(() => {
    const values = this.values();
    if (values.length < 2) {
      return '';
    }
    const w = this.width();
    const h = this.height();
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    const step = w / (values.length - 1);
    return values
      .map((v, i) => `${(i * step).toFixed(2)},${(h - ((v - min) / range) * h).toFixed(2)}`)
      .join(' ');
  });

  readonly areaPoints = computed(() => {
    const points = this.points();
    if (!points) {
      return '';
    }
    return `0,${this.height()} ${points} ${this.width()},${this.height()}`;
  });
}
