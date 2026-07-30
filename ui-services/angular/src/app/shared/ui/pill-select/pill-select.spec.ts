import { TestBed } from '@angular/core/testing';

import { PillSelect } from './pill-select';

describe('PillSelect', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [PillSelect] }).compileComponents();
  });

  it('renders an option per entry and updates the value model on change', () => {
    const fixture = TestBed.createComponent(PillSelect);
    fixture.componentRef.setInput('options', [
      { label: 'All', value: 'all' },
      { label: 'Violations', value: 'violation' },
    ]);
    fixture.componentRef.setInput('value', 'all');
    fixture.detectChanges();

    const select: HTMLSelectElement = fixture.nativeElement.querySelector('select');
    expect(select.options.length).toBe(2);

    select.value = 'violation';
    select.dispatchEvent(new Event('change'));
    fixture.detectChanges();

    expect(fixture.componentInstance.value()).toBe('violation');
  });
});
