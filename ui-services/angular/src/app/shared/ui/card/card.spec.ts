import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { Card } from './card';

@Component({
  imports: [Card],
  template: `
    <app-card title="Panel Title">
      <span card-actions>Action</span>
      <p>Body content</p>
    </app-card>
  `,
})
class HostComponent {}

describe('Card', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({ imports: [HostComponent] }).compileComponents();
  });

  it('renders the title, projected actions, and body content', () => {
    const fixture = TestBed.createComponent(HostComponent);
    fixture.detectChanges();
    const el: HTMLElement = fixture.nativeElement;

    expect(el.querySelector('h2')?.textContent).toContain('Panel Title');
    expect(el.textContent).toContain('Action');
    expect(el.textContent).toContain('Body content');
  });

  it('omits the title row when no title is given', () => {
    const fixture = TestBed.createComponent(Card);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('h2')).toBeNull();
  });
});
