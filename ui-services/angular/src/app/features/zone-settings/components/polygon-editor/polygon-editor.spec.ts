import { TestBed } from '@angular/core/testing';

import { PolygonEditor } from './polygon-editor';

function create(frameWidth = 640, frameHeight = 480, disabled = false) {
  const fixture = TestBed.createComponent(PolygonEditor);
  fixture.componentRef.setInput('streamUrl', 'http://example.test/api/stream');
  fixture.componentRef.setInput('frameWidth', frameWidth);
  fixture.componentRef.setInput('frameHeight', frameHeight);
  fixture.componentRef.setInput('disabled', disabled);
  fixture.detectChanges();

  const svg: SVGSVGElement = fixture.nativeElement.querySelector('svg');
  // Stub getScreenCTM to an identity matrix so client coordinates map 1:1 to frame
  // pixels -- verifies the click -> normalized conversion without depending on real
  // page layout (§B.3's getScreenCTM().inverse() mechanic).
  svg.getScreenCTM = () => new DOMMatrix();

  return { fixture, svg };
}

function click(svg: SVGSVGElement, clientX: number, clientY: number): void {
  svg.dispatchEvent(new MouseEvent('click', { clientX, clientY, bubbles: true }));
}

describe('PolygonEditor', () => {
  beforeEach(() => {
    TestBed.configureTestingModule({ imports: [PolygonEditor] });
  });

  it('converts a click into a normalized point via getScreenCTM', () => {
    const { fixture, svg } = create(640, 480);
    click(svg, 64, 48);
    fixture.detectChanges();

    expect(fixture.componentInstance.points()).toEqual([[0.1, 0.1]]);
  });

  it('does not add points while disabled', () => {
    const { fixture, svg } = create(640, 480, true);
    click(svg, 64, 48);
    fixture.detectChanges();

    expect(fixture.componentInstance.points()).toEqual([]);
  });

  it('does not treat a click near the first point as closing before 3 points exist (min-3 rule)', () => {
    const { fixture, svg } = create(640, 480);
    click(svg, 64, 48);
    click(svg, 66, 50); // within close-tolerance of the first point, but only 2 points so far
    fixture.detectChanges();

    expect(fixture.componentInstance.points().length).toBe(2);
  });

  it('treats a click near the first point as closing the polygon once there are >= 3 points', () => {
    const { fixture, svg } = create(640, 480);
    click(svg, 64, 48); // [0.1, 0.1]
    click(svg, 384, 48); // [0.6, 0.1]
    click(svg, 384, 288); // [0.6, 0.6]
    fixture.detectChanges();
    expect(fixture.componentInstance.points().length).toBe(3);

    click(svg, 64, 48); // clicking the first point again
    fixture.detectChanges();

    expect(fixture.componentInstance.points().length).toBe(3);
  });

  it('clears when the bound points model is reset externally', () => {
    const { fixture, svg } = create(640, 480);
    click(svg, 64, 48);
    fixture.detectChanges();
    expect(fixture.componentInstance.points().length).toBe(1);

    fixture.componentRef.setInput('points', []);
    fixture.detectChanges();

    expect(fixture.componentInstance.points()).toEqual([]);
  });
});
