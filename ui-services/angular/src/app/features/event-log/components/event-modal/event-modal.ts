import { DatePipe } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  HostListener,
  effect,
  input,
  output,
  viewChild,
} from '@angular/core';

import { EventRecord } from '../../../../core/models/event.model';

@Component({
  selector: 'app-event-modal',
  imports: [DatePipe],
  templateUrl: './event-modal.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class EventModal {
  readonly event = input.required<EventRecord>();
  readonly snapshotUrl = input.required<string>();
  /** The currently *deployed* model version -- not necessarily the one that produced this
   * (possibly much older) event, since EventRecord carries no per-event model provenance. */
  readonly modelVersion = input<string | null>(null);
  readonly hasPrevious = input(false);
  readonly hasNext = input(false);

  readonly close = output<void>();
  readonly previous = output<void>();
  readonly next = output<void>();

  private readonly dialog = viewChild<ElementRef<HTMLElement>>('dialog');

  constructor() {
    effect(() => {
      this.event();
      queueMicrotask(() => this.dialog()?.nativeElement.focus());
    });
  }

  @HostListener('document:keydown', ['$event'])
  onKeydown(domEvent: KeyboardEvent): void {
    if (domEvent.key === 'Escape') {
      this.close.emit();
    } else if (domEvent.key === 'ArrowLeft' && this.hasPrevious()) {
      this.previous.emit();
    } else if (domEvent.key === 'ArrowRight' && this.hasNext()) {
      this.next.emit();
    } else if (domEvent.key === 'Tab') {
      this.trapFocus(domEvent);
    }
  }

  onBackdropClick(): void {
    this.close.emit();
  }

  confidencePercent(confidence: number): number {
    return Math.round(confidence * 100);
  }

  private trapFocus(domEvent: KeyboardEvent): void {
    const root = this.dialog()?.nativeElement;
    if (!root) {
      return;
    }
    const focusables = root.querySelectorAll<HTMLElement>(
      'button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
    );
    if (focusables.length === 0) {
      return;
    }
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (domEvent.shiftKey && document.activeElement === first) {
      domEvent.preventDefault();
      last.focus();
    } else if (!domEvent.shiftKey && document.activeElement === last) {
      domEvent.preventDefault();
      first.focus();
    }
  }
}
