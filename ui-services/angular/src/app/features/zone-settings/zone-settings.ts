import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { catchError, of } from 'rxjs';

import { ApiService } from '../../core/services/api.service';
import { ZoneMode, ZoneSettings as ZoneSettingsData, ZoneSettingsRequest } from '../../core/models/zone.model';
import { validatePolygon } from '../../core/utils/validate-polygon';
import { Badge } from '../../shared/ui/badge/badge';
import { Card } from '../../shared/ui/card/card';
import { PolygonEditor } from './components/polygon-editor/polygon-editor';

const DEFAULT_ZONE_NAME = 'Zone 1';

@Component({
  selector: 'app-zone-settings',
  imports: [Card, Badge, PolygonEditor],
  templateUrl: './zone-settings.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ZoneSettings {
  private readonly api = inject(ApiService);

  readonly streamUrl = this.api.streamUrl();

  readonly loading = signal(true);
  readonly saving = signal(false);
  readonly mode = signal<ZoneMode>('full_camera');
  readonly draftPoints = signal<[number, number][]>([]);
  readonly saved = signal<ZoneSettingsData | null>(null);
  readonly errors = signal<string[]>([]);

  readonly dirty = computed(() => {
    const saved = this.saved();
    if (!saved) {
      return this.mode() !== 'full_camera' || this.draftPoints().length > 0;
    }
    if (this.mode() !== saved.mode) {
      return true;
    }
    if (this.mode() !== 'polygon') {
      return false;
    }
    const savedPoints = saved.polygon?.points ?? [];
    return JSON.stringify(savedPoints) !== JSON.stringify(this.draftPoints());
  });

  constructor() {
    this.api
      .getZoneSettings()
      .pipe(catchError(() => of(null)))
      .subscribe((settings) => {
        this.loading.set(false);
        if (settings) {
          this.applySettings(settings);
        }
      });
  }

  /** Selecting Full Camera View disables the editor without clearing the draft (§10-12) --
   * so switching back to Polygon Zone Selection restores whatever was being drawn. */
  selectMode(mode: ZoneMode): void {
    if (mode === this.mode()) {
      return;
    }
    this.mode.set(mode);
    if (mode === 'polygon' && this.draftPoints().length === 0) {
      this.draftPoints.set(this.saved()?.polygon?.points ?? []);
    }
    this.errors.set([]);
  }

  /** Resets the draft only -- never the server (§10-12). */
  clear(): void {
    this.draftPoints.set([]);
    this.errors.set([]);
  }

  save(): void {
    if (this.mode() === 'polygon') {
      const clientErrors = validatePolygon(this.draftPoints());
      if (clientErrors.length > 0) {
        this.errors.set(clientErrors);
        return;
      }
    }

    this.saving.set(true);
    this.errors.set([]);
    const body: ZoneSettingsRequest = {
      mode: this.mode(),
      polygon:
        this.mode() === 'polygon'
          ? { name: this.saved()?.polygon?.name ?? DEFAULT_ZONE_NAME, points: this.draftPoints() }
          : null,
    };

    this.api
      .saveZoneSettings(body)
      .pipe(
        catchError((err: HttpErrorResponse) => {
          this.saving.set(false);
          this.errors.set([extractServerErrorMessage(err)]);
          return of(null);
        }),
      )
      .subscribe((settings) => {
        this.saving.set(false);
        if (settings) {
          this.applySettings(settings);
        }
      });
  }

  private applySettings(settings: ZoneSettingsData): void {
    this.saved.set(settings);
    this.mode.set(settings.mode);
    this.draftPoints.set(settings.polygon?.points ?? []);
    this.errors.set([]);
  }
}

function extractServerErrorMessage(err: HttpErrorResponse): string {
  const detail = err.error?.detail;
  return typeof detail === 'string' ? detail : 'Could not save zone settings.';
}
