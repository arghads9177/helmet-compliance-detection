import { ChangeDetectionStrategy, Component, computed, input, signal } from '@angular/core';

@Component({
  selector: 'app-detection-overlay',
  templateUrl: './detection-overlay.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class DetectionOverlay {
  readonly personCount = input(0);
  readonly helmetCount = input(0);
  readonly noHelmetCount = input(0);
  readonly complianceState = input('—');
  readonly zoneMode = input('full_camera');
  readonly personsOutsideZone = input(0);

  readonly isPolygonMode = computed(() => this.zoneMode() === 'polygon');

  readonly collapsed = signal(false);

  toggle(): void {
    this.collapsed.update((value) => !value);
  }
}
