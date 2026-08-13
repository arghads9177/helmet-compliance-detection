import { TestBed } from '@angular/core/testing';

import { DetectionOverlay } from './detection-overlay';

describe('DetectionOverlay', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [DetectionOverlay] }).compileComponents();
  });

  it('renders live counts and compliance state', () => {
    const fixture = TestBed.createComponent(DetectionOverlay);
    fixture.componentRef.setInput('personCount', 2);
    fixture.componentRef.setInput('helmetCount', 1);
    fixture.componentRef.setInput('noHelmetCount', 1);
    fixture.componentRef.setInput('complianceState', 'VIOLATION_ACTIVE');
    fixture.detectChanges();

    const text = fixture.nativeElement.textContent;
    expect(text).toContain('2');
    expect(text).toContain('VIOLATION_ACTIVE');
  });

  it('collapses the detail list when the chevron is toggled', () => {
    const fixture = TestBed.createComponent(DetectionOverlay);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('dl')).toBeTruthy();

    fixture.nativeElement.querySelector('button').click();
    fixture.detectChanges();

    expect(fixture.nativeElement.querySelector('dl')).toBeNull();
  });

  it('shows the Outside zone row with its count in polygon mode', () => {
    const fixture = TestBed.createComponent(DetectionOverlay);
    fixture.componentRef.setInput('zoneMode', 'polygon');
    fixture.componentRef.setInput('personsOutsideZone', 3);
    fixture.detectChanges();

    const text = fixture.nativeElement.textContent;
    expect(text).toContain('Outside zone');
    expect(text).toContain('3');
  });

  it('hides the Outside zone row in full_camera mode', () => {
    const fixture = TestBed.createComponent(DetectionOverlay);
    fixture.componentRef.setInput('zoneMode', 'full_camera');
    fixture.componentRef.setInput('personsOutsideZone', 3);
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).not.toContain('Outside zone');
  });
});
