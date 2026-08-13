import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideRouter } from '@angular/router';
import { TestBed } from '@angular/core/testing';

import { Nav } from './nav';

describe('Nav', () => {
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Nav],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('renders routerLinks to all three pages', () => {
    const fixture = TestBed.createComponent(Nav);
    fixture.detectChanges();
    httpMock.expectOne(() => true).flush({
      status: 'ok',
      model_loaded: true,
      model_version: 'round1',
      device: 'cpu',
    });

    const links = fixture.nativeElement.querySelectorAll('a[routerLink]');
    expect(links.length).toBe(3);
    expect(links[0].textContent).toContain('Live Monitoring');
    expect(links[1].textContent).toContain('Event Log');
    expect(links[2].textContent).toContain('Zone Settings');
  });
});
