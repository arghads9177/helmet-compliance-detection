import { ChangeDetectionStrategy, Component, ElementRef, computed, input, model, signal, viewChild } from '@angular/core';

/** Screen-space click tolerance (as a fraction of the smaller frame dimension) for
 * treating a click as "on the first handle" -- the documented close-the-polygon gesture
 * (spec §B.3) -- even when the click lands just outside the handle's actual hit area. */
const CLOSE_TOLERANCE_FRACTION = 0.03;
const HANDLE_RADIUS = 8; // frame pixels; scales with the SVG viewBox like everything else

@Component({
  selector: 'app-polygon-editor',
  templateUrl: './polygon-editor.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PolygonEditor {
  readonly streamUrl = input.required<string>();
  readonly frameWidth = input.required<number>();
  readonly frameHeight = input.required<number>();
  readonly disabled = input(false);
  readonly points = model<[number, number][]>([]);

  private readonly svgRef = viewChild.required<ElementRef<SVGSVGElement>>('svgRef');

  readonly cursorPoint = signal<[number, number] | null>(null);
  readonly draggingIndex = signal<number | null>(null);
  readonly handleRadius = HANDLE_RADIUS;

  readonly viewBox = computed(() => `0 0 ${this.frameWidth() || 1} ${this.frameHeight() || 1}`);

  readonly pixelPoints = computed(() =>
    this.points()
      .map(([x, y]) => `${x * this.frameWidth()},${y * this.frameHeight()}`)
      .join(' '),
  );

  readonly cursorEdge = computed(() => {
    const pts = this.points();
    const cursor = this.cursorPoint();
    if (this.disabled() || pts.length === 0 || !cursor || this.draggingIndex() !== null) {
      return null;
    }
    const [lastX, lastY] = pts[pts.length - 1];
    return {
      x1: lastX * this.frameWidth(),
      y1: lastY * this.frameHeight(),
      x2: cursor[0] * this.frameWidth(),
      y2: cursor[1] * this.frameHeight(),
    };
  });

  onSvgClick(event: MouseEvent): void {
    if (this.disabled()) {
      return;
    }
    const framePoint = this.toFramePoint(event);
    if (!framePoint) {
      return;
    }
    const current = this.points();
    if (current.length >= 3 && this.isNearFirstPoint(framePoint, current[0])) {
      // Clicking (or clicking near) the first handle is the documented "close the
      // polygon" gesture -- the shape already renders closed once there are >=3 points,
      // so this is a no-op rather than a state change.
      return;
    }
    const normalized = this.clamp([framePoint[0] / this.frameWidth(), framePoint[1] / this.frameHeight()]);
    this.points.set([...current, normalized]);
  }

  onHandleClick(event: MouseEvent): void {
    // Stops a click directly on an existing handle (most usefully the first one) from
    // also bubbling to onSvgClick and adding a duplicate point on top of it.
    event.stopPropagation();
  }

  onHandlePointerDown(index: number, event: PointerEvent): void {
    if (this.disabled()) {
      return;
    }
    event.stopPropagation();
    this.draggingIndex.set(index);
    (event.target as Element).setPointerCapture(event.pointerId);
  }

  onSvgPointerMove(event: PointerEvent): void {
    if (this.disabled()) {
      return;
    }
    const framePoint = this.toFramePoint(event);
    if (!framePoint) {
      return;
    }
    const normalized = this.clamp([framePoint[0] / this.frameWidth(), framePoint[1] / this.frameHeight()]);
    const dragging = this.draggingIndex();
    if (dragging !== null) {
      const updated = [...this.points()];
      updated[dragging] = normalized;
      this.points.set(updated);
    } else {
      this.cursorPoint.set(normalized);
    }
  }

  onSvgPointerUp(): void {
    this.draggingIndex.set(null);
  }

  private isNearFirstPoint(framePoint: [number, number], first: [number, number]): boolean {
    const [fx, fy] = [first[0] * this.frameWidth(), first[1] * this.frameHeight()];
    const distance = Math.hypot(framePoint[0] - fx, framePoint[1] - fy);
    const tolerance = Math.min(this.frameWidth(), this.frameHeight()) * CLOSE_TOLERANCE_FRACTION;
    return distance <= tolerance;
  }

  private clamp([x, y]: [number, number]): [number, number] {
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
  }

  private toFramePoint(event: MouseEvent): [number, number] | null {
    if (!this.frameWidth() || !this.frameHeight()) {
      return null;
    }
    const svg = this.svgRef().nativeElement;
    const ctm = svg.getScreenCTM();
    if (!ctm) {
      return null;
    }
    const inverse = ctm.inverse();
    // Manual 2x3 affine transform rather than SVGPoint.matrixTransform() -- the legacy
    // SVGPoint API rejects a plain DOMMatrix as "not an SVGMatrix" in some engines even
    // though the two are the same affine shape here (no rotation/skew), so this sidesteps
    // that entirely while computing the identical result.
    const x = inverse.a * event.clientX + inverse.c * event.clientY + inverse.e;
    const y = inverse.b * event.clientX + inverse.d * event.clientY + inverse.f;
    return [x, y];
  }
}
