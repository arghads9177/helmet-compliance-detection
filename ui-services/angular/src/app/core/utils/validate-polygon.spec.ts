import { validatePolygon } from './validate-polygon';

describe('validatePolygon', () => {
  it('rejects fewer than 3 points', () => {
    expect(validatePolygon([[0.1, 0.1], [0.2, 0.2]])).toEqual([
      'Please select at least 3 points to create a valid polygon.',
    ]);
  });

  it('rejects points outside the unit square', () => {
    expect(
      validatePolygon([[0.1, 0.1], [1.2, 0.2], [0.3, 0.3]]),
    ).toEqual(['Polygon points must be inside the camera frame.']);
  });

  it('rejects consecutive duplicate points', () => {
    expect(
      validatePolygon([[0.1, 0.1], [0.1, 0.1], [0.5, 0.5]]),
    ).toEqual(['Remove duplicate consecutive points.']);
  });

  it('rejects a self-intersecting (bowtie) polygon', () => {
    expect(
      validatePolygon([[0.1, 0.1], [0.6, 0.6], [0.6, 0.1], [0.1, 0.6]]),
    ).toEqual(['Invalid polygon. Please select a non-self-intersecting zone.']);
  });

  it('rejects a polygon below the minimum area fraction', () => {
    expect(
      validatePolygon([[0.5, 0.5], [0.501, 0.5], [0.501, 0.501]]),
    ).toEqual(['The selected zone is too small.']);
  });

  it('accepts a valid polygon', () => {
    expect(
      validatePolygon([[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]]),
    ).toEqual([]);
  });
});
