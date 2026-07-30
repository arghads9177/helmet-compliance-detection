import { RelativeTimePipe } from './relative-time.pipe';

describe('RelativeTimePipe', () => {
  const pipe = new RelativeTimePipe();

  it('renders an em dash for a missing timestamp', () => {
    expect(pipe.transform(null)).toBe('—');
    expect(pipe.transform(undefined)).toBe('—');
  });

  it('renders "just now" for timestamps within the last 10 seconds', () => {
    expect(pipe.transform(new Date(Date.now() - 3000))).toBe('just now');
  });

  it('renders seconds, minutes, hours, and days at the right breakpoints', () => {
    expect(pipe.transform(new Date(Date.now() - 45_000))).toBe('45s ago');
    expect(pipe.transform(new Date(Date.now() - 5 * 60_000))).toBe('5m ago');
    expect(pipe.transform(new Date(Date.now() - 3 * 3_600_000))).toBe('3h ago');
    expect(pipe.transform(new Date(Date.now() - 2 * 86_400_000))).toBe('2d ago');
  });

  it('accepts an ISO string as well as a Date', () => {
    const iso = new Date(Date.now() - 90_000).toISOString();
    expect(pipe.transform(iso)).toBe('1m ago');
  });
});
