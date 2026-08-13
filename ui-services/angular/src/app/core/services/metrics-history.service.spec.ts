import { TestBed } from '@angular/core/testing';

import { MetricsHistoryService } from './metrics-history.service';
import { StatusResponse } from '../models/status.model';

function statusWith(overrides: Partial<StatusResponse>): StatusResponse {
  return {
    camera_connected: true,
    camera_url: 'http://example.test/video',
    fps: 12,
    compliance_state: 'NO_VIOLATION',
    person_count: 0,
    helmet_count: 0,
    no_helmet_count: 0,
    total_violations: 0,
    last_violation_time: null,
    model_version: 'round1',
    frame_width: 640,
    frame_height: 480,
    zone_mode: 'full_camera',
    zone_name: null,
    persons_outside_zone: 0,
    ...overrides,
  };
}

describe('MetricsHistoryService', () => {
  let service: MetricsHistoryService;

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [MetricsHistoryService] });
    service = TestBed.inject(MetricsHistoryService);
  });

  it('has no delta until at least one sample has been recorded', () => {
    expect(service.personsDelta()).toBeNull();
  });

  it('builds a per-field series in recording order', () => {
    service.record(statusWith({ person_count: 1 }));
    service.record(statusWith({ person_count: 3 }));
    expect(service.personsSeries()).toEqual([1, 3]);
  });

  it('caps the ring buffer at 120 samples, dropping the oldest first', () => {
    for (let i = 0; i < 130; i++) {
      service.record(statusWith({ person_count: i }));
    }
    const series = service.personsSeries();
    expect(series.length).toBe(120);
    expect(series[0]).toBe(10);
    expect(series[series.length - 1]).toBe(129);
  });

  it('computes delta against ~60 samples ago once enough history exists', () => {
    for (let i = 0; i <= 60; i++) {
      service.record(statusWith({ no_helmet_count: i }));
    }
    // latest sample is index 60 (value 60); lookback of 60 lands on index 0 (value 0).
    expect(service.noHelmetDelta()).toBe(60);
  });

  it('clamps the lookback to the oldest sample when history is shorter than the window', () => {
    service.record(statusWith({ helmet_count: 2 }));
    service.record(statusWith({ helmet_count: 5 }));
    expect(service.helmetDelta()).toBe(3);
  });
});
