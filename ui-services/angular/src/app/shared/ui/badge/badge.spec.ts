import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { Badge } from './badge';

@Component({
  imports: [Badge],
  template: `<app-badge variant="danger">Violation</app-badge>`,
})
class HostComponent {}

describe('Badge', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [HostComponent] }).compileComponents();
  });

  it('always renders a text label alongside the status dot -- never color alone', () => {
    const fixture = TestBed.createComponent(HostComponent);
    fixture.detectChanges();
    const el: HTMLElement = fixture.nativeElement;

    expect(el.textContent).toContain('Violation');
    expect(el.querySelector('span')).toBeTruthy();
  });

  it('defaults to the neutral variant', () => {
    const fixture = TestBed.createComponent(Badge);
    fixture.detectChanges();
    expect(fixture.componentInstance.variant()).toBe('neutral');
  });
});
