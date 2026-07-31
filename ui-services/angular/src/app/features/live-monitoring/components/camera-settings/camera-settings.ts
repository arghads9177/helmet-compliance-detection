import { ChangeDetectionStrategy, Component, inject, input, signal } from '@angular/core';
import { catchError, of } from 'rxjs';

import { StatusResponse } from '../../../../core/models/status.model';
import { ApiService } from '../../../../core/services/api.service';

@Component({
  selector: 'app-camera-settings',
  templateUrl: './camera-settings.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class CameraSettings {
  private readonly api = inject(ApiService);

  readonly status = input<StatusResponse | null>(null);

  readonly open = signal(false);
  readonly urlDraft = signal('');
  readonly submitting = signal(false);
  readonly errorMessage = signal<string | null>(null);

  toggle(): void {
    if (!this.open()) {
      this.urlDraft.set(this.status()?.camera_url ?? '');
      this.errorMessage.set(null);
    }
    this.open.update((value) => !value);
  }

  onUrlInput(event: Event): void {
    this.urlDraft.set((event.target as HTMLInputElement).value);
  }

  connect(): void {
    const url = this.urlDraft().trim();
    if (!url) {
      this.errorMessage.set('Enter a camera URL first.');
      return;
    }
    this.submitting.set(true);
    this.errorMessage.set(null);
    this.api
      .connectCamera(url)
      .pipe(
        catchError(() => {
          this.errorMessage.set('Could not reach the API to connect.');
          return of(null);
        }),
      )
      .subscribe((response) => {
        this.submitting.set(false);
        if (response && !response.camera_connected) {
          this.errorMessage.set(response.message);
        }
      });
  }

  disconnect(): void {
    this.submitting.set(true);
    this.errorMessage.set(null);
    this.api
      .disconnectCamera()
      .pipe(
        catchError(() => {
          this.errorMessage.set('Could not reach the API to disconnect.');
          return of(null);
        }),
      )
      .subscribe(() => this.submitting.set(false));
  }
}
