import { provideRouter } from '@angular/router';
import { TestBed } from '@angular/core/testing';

import { Nav } from './nav';

describe('Nav', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Nav],
      providers: [provideRouter([])],
    }).compileComponents();
  });

  it('renders links to both pages', () => {
    const fixture = TestBed.createComponent(Nav);
    fixture.detectChanges();
    const links = fixture.nativeElement.querySelectorAll('a');
    expect(links.length).toBe(2);
    expect(links[0].textContent).toContain('Live Monitoring');
    expect(links[1].textContent).toContain('Event Log');
  });
});
