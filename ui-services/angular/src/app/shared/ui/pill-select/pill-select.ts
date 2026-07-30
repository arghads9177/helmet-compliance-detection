import { ChangeDetectionStrategy, Component, input, model } from '@angular/core';

export interface PillSelectOption {
  label: string;
  value: string;
}

@Component({
  selector: 'app-pill-select',
  templateUrl: './pill-select.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PillSelect {
  readonly label = input<string>();
  readonly options = input.required<PillSelectOption[]>();
  readonly value = model('');

  onChange(event: Event): void {
    this.value.set((event.target as HTMLSelectElement).value);
  }
}
