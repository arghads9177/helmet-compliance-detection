import { DatePipe, DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { RouterLink } from '@angular/router';

import { StatusResponse } from '../../../../core/models/status.model';
import { Badge } from '../../../../shared/ui/badge/badge';
import { CameraSettings } from '../camera-settings/camera-settings';
import { DetectionOverlay } from '../detection-overlay/detection-overlay';

export type CameraDisplayState = 'no_person' | 'compliant' | 'violation';

const STATE_CHIP_CLASSES: Record<CameraDisplayState, string> = {
  no_person: 'bg-surface-3/80 text-text-dim',
  compliant: 'bg-ok-500/20 text-ok-400',
  violation: 'bg-danger-500/20 text-danger-400',
};

@Component({
  selector: 'app-video-panel',
  imports: [DatePipe, DecimalPipe, RouterLink, Badge, DetectionOverlay, CameraSettings],
  templateUrl: './video-panel.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class VideoPanel {
  readonly streamUrl = input.required<string>();
  readonly status = input<StatusResponse | null>(null);
  readonly statusUnreachable = input(false);
  readonly cameraDisplayState = input.required<CameraDisplayState>();
  readonly isViolationActive = input(false);

  readonly stateChipClasses = computed(() => STATE_CHIP_CLASSES[this.cameraDisplayState()]);

  readonly detectionAreaLabel = computed(() => {
    const status = this.status();
    if (status?.zone_mode === 'polygon') {
      return `Detection Area: ${status.zone_name ?? 'Zone'}`;
    }
    return 'Detection Area: Full Camera View';
  });
}
