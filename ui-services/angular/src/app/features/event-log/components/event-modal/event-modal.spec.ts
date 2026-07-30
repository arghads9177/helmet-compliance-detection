import { TestBed } from '@angular/core/testing';

import { EventModal } from './event-modal';
import { EventRecord } from '../../../../core/models/event.model';

const sampleEvent: EventRecord = {
  eventId: 'EVT0001',
  cameraId: 'CAM001',
  eventType: 'helmet_violation',
  detection: [{ class_name: 'no_helmet', confidence: 0.91, box: [1, 2, 3, 4] }],
  timestamp: '2026-07-24T14:10:25',
  snapshot: 'outputs/inference/images/EVT0001.jpg',
};

describe('EventModal', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [EventModal] }).compileComponents();
  });

  function create(overrides: Partial<{ hasPrevious: boolean; hasNext: boolean }> = {}) {
    const fixture = TestBed.createComponent(EventModal);
    fixture.componentRef.setInput('event', sampleEvent);
    fixture.componentRef.setInput('snapshotUrl', 'http://example.test/api/events/EVT0001/snapshot');
    fixture.componentRef.setInput('hasPrevious', overrides.hasPrevious ?? false);
    fixture.componentRef.setInput('hasNext', overrides.hasNext ?? false);
    fixture.detectChanges();
    return fixture;
  }

  it('renders the snapshot image, event id, camera, and detection confidence', () => {
    const fixture = create();
    const img: HTMLImageElement = fixture.nativeElement.querySelector(
      'img[alt="Evidence snapshot for EVT0001"]',
    );
    expect(img.src).toBe('http://example.test/api/events/EVT0001/snapshot');
    expect(fixture.nativeElement.textContent).toContain('EVT0001');
    expect(fixture.nativeElement.textContent).toContain('CAM001');
    expect(fixture.nativeElement.textContent).toContain('91%');
  });

  it('emits close when the close button is clicked', () => {
    const fixture = create();
    const closeSpy = jasmine.createSpy('close');
    fixture.componentInstance.close.subscribe(closeSpy);

    fixture.nativeElement.querySelector('button[aria-label="Close"]').click();
    expect(closeSpy).toHaveBeenCalled();
  });

  it('emits close on Escape and next/previous on arrow keys when enabled', () => {
    const fixture = create({ hasPrevious: true, hasNext: true });
    const closeSpy = jasmine.createSpy('close');
    const nextSpy = jasmine.createSpy('next');
    const prevSpy = jasmine.createSpy('previous');
    fixture.componentInstance.close.subscribe(closeSpy);
    fixture.componentInstance.next.subscribe(nextSpy);
    fixture.componentInstance.previous.subscribe(prevSpy);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));

    expect(closeSpy).toHaveBeenCalled();
    expect(nextSpy).toHaveBeenCalled();
    expect(prevSpy).toHaveBeenCalled();
  });

  it('disables the previous/next buttons when there is nothing to step to', () => {
    const fixture = create({ hasPrevious: false, hasNext: false });
    const buttons: HTMLButtonElement[] = Array.from(fixture.nativeElement.querySelectorAll('button'));
    const prevBtn = buttons.find((b) => b.textContent?.includes('Previous'));
    const nextBtn = buttons.find((b) => b.textContent?.includes('Next'));
    expect(prevBtn?.disabled).toBe(true);
    expect(nextBtn?.disabled).toBe(true);
  });
});
