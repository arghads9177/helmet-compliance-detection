/** Client-side mirror of `ml/postprocessing/zone.py`'s `validate_polygon` -- same checks,
 * same order, same messages, so a client-caught error and a server 422 read identically in
 * the zone-settings `errors` signal. Kept as a plain port rather than a shared package
 * since the two run in different languages and this is the only Angular consumer. */

const DUPLICATE_POINT_TOLERANCE = 1e-4;
const MIN_POLYGON_AREA_FRACTION = 0.005; // fraction of the (normalized, unit-square) frame

export function validatePolygon(points: [number, number][]): string[] {
  if (points.length < 3) {
    return ['Please select at least 3 points to create a valid polygon.'];
  }

  if (points.some(([x, y]) => !(x >= 0 && x <= 1 && y >= 0 && y <= 1))) {
    return ['Polygon points must be inside the camera frame.'];
  }

  if (hasConsecutiveDuplicates(points)) {
    return ['Remove duplicate consecutive points.'];
  }

  if (isSelfIntersecting(points)) {
    return ['Invalid polygon. Please select a non-self-intersecting zone.'];
  }

  if (shoelaceArea(points) < MIN_POLYGON_AREA_FRACTION) {
    return ['The selected zone is too small.'];
  }

  return [];
}

function hasConsecutiveDuplicates(points: [number, number][]): boolean {
  const n = points.length;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % n];
    if (Math.abs(x1 - x2) < DUPLICATE_POINT_TOLERANCE && Math.abs(y1 - y2) < DUPLICATE_POINT_TOLERANCE) {
      return true;
    }
  }
  return false;
}

function shoelaceArea(points: [number, number][]): number {
  const n = points.length;
  let area = 0;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % n];
    area += x1 * y2 - x2 * y1;
  }
  return Math.abs(area) / 2;
}

function isSelfIntersecting(points: [number, number][]): boolean {
  const n = points.length;
  const edges: [[number, number], [number, number]][] = points.map((p, i) => [p, points[(i + 1) % n]]);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (j === (i + 1) % n || i === (j + 1) % n) {
        continue; // adjacent edges share a vertex by construction, not a crossing
      }
      if (segmentsIntersect(edges[i][0], edges[i][1], edges[j][0], edges[j][1])) {
        return true;
      }
    }
  }
  return false;
}

function orientation(p: [number, number], q: [number, number], r: [number, number]): number {
  const val = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  if (Math.abs(val) < 1e-12) {
    return 0;
  }
  return val > 0 ? 1 : 2;
}

function onSegment(p: [number, number], q: [number, number], r: [number, number]): boolean {
  return (
    Math.min(p[0], r[0]) <= q[0] &&
    q[0] <= Math.max(p[0], r[0]) &&
    Math.min(p[1], r[1]) <= q[1] &&
    q[1] <= Math.max(p[1], r[1])
  );
}

function segmentsIntersect(
  p1: [number, number],
  q1: [number, number],
  p2: [number, number],
  q2: [number, number],
): boolean {
  const o1 = orientation(p1, q1, p2);
  const o2 = orientation(p1, q1, q2);
  const o3 = orientation(p2, q2, p1);
  const o4 = orientation(p2, q2, q1);

  if (o1 !== o2 && o3 !== o4) {
    return true;
  }

  if (o1 === 0 && onSegment(p1, p2, q1)) return true;
  if (o2 === 0 && onSegment(p1, q2, q1)) return true;
  if (o3 === 0 && onSegment(p2, p1, q2)) return true;
  if (o4 === 0 && onSegment(p2, q1, q2)) return true;

  return false;
}
