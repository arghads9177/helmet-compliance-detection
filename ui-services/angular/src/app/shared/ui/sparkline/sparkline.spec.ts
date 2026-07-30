import { TestBed } from '@angular/core/testing';

import { Sparkline } from './sparkline';

describe('Sparkline', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [Sparkline] }).compileComponents();
  });

  it('renders no polyline when fewer than two values are given', () => {
    const fixture = TestBed.createComponent(Sparkline);
    fixture.componentRef.setInput('values', [5]);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('polyline')).toBeNull();
  });

  it('maps a flat series to a single horizontal line without dividing by zero', () => {
    const fixture = TestBed.createComponent(Sparkline);
    fixture.componentRef.setInput('values', [3, 3, 3]);
    fixture.componentRef.setInput('width', 60);
    fixture.componentRef.setInput('height', 20);
    fixture.detectChanges();

    const polyline: SVGPolylineElement = fixture.nativeElement.querySelector('polyline');
    expect(polyline).toBeTruthy();
    expect(polyline.getAttribute('points')).toBe('0.00,20.00 30.00,20.00 60.00,20.00');
  });

  it('scales the min/max of the series across the full height', () => {
    const fixture = TestBed.createComponent(Sparkline);
    fixture.componentRef.setInput('values', [0, 10]);
    fixture.componentRef.setInput('width', 10);
    fixture.componentRef.setInput('height', 10);
    fixture.detectChanges();

    const polyline: SVGPolylineElement = fixture.nativeElement.querySelector('polyline');
    expect(polyline.getAttribute('points')).toBe('0.00,10.00 10.00,0.00');
  });
});
