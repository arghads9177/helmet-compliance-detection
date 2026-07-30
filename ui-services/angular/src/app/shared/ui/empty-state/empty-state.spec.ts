import { TestBed } from '@angular/core/testing';

import { EmptyState } from './empty-state';

describe('EmptyState', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [EmptyState] }).compileComponents();
  });

  it('renders the given message and a default icon', () => {
    const fixture = TestBed.createComponent(EmptyState);
    fixture.componentRef.setInput('message', 'No activity recorded');
    fixture.detectChanges();

    expect(fixture.nativeElement.textContent).toContain('No activity recorded');
    expect(fixture.nativeElement.querySelector('svg')).toBeTruthy();
  });
});
