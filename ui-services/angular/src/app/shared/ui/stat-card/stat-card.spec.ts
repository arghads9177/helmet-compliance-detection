import { TestBed } from '@angular/core/testing';

import { StatCard } from './stat-card';

describe('StatCard', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [StatCard] }).compileComponents();
  });

  function create(inputs: Record<string, unknown>) {
    const fixture = TestBed.createComponent(StatCard);
    for (const [key, value] of Object.entries(inputs)) {
      fixture.componentRef.setInput(key, value);
    }
    fixture.detectChanges();
    return fixture;
  }

  it('renders the label and numeral', () => {
    const fixture = create({ label: 'No Helmet', value: 3 });
    expect(fixture.nativeElement.textContent).toContain('No Helmet');
    expect(fixture.nativeElement.textContent).toContain('3');
  });

  it('colors an upward delta as good when up is the favorable direction', () => {
    const fixture = create({ label: 'Persons', value: 5, delta: 2, deltaGoodDirection: 'up' });
    const chip = fixture.nativeElement.querySelector('.text-ok-400');
    expect(chip).toBeTruthy();
    expect(chip.textContent).toContain('▲');
  });

  it('colors an upward delta as bad when down is the favorable direction (e.g. no-helmet count)', () => {
    const fixture = create({ label: 'No Helmet', value: 3, delta: 1, deltaGoodDirection: 'down' });
    const chip = fixture.nativeElement.querySelector('.text-danger-400');
    expect(chip).toBeTruthy();
  });

  it('hides the delta chip entirely when delta is null', () => {
    const fixture = create({ label: 'Persons', value: 5, delta: null });
    expect(fixture.nativeElement.textContent).not.toContain('vs 60s ago');
  });

  it('applies the inset glow class only when glow is true', () => {
    const fixture = create({ label: 'No Helmet', value: 1, glow: true });
    expect(fixture.nativeElement.firstElementChild.className).toContain('shadow-[inset');
  });
});
