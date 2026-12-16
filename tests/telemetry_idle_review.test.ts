import { describe, expect, it } from 'vitest';
import { formatTelemetryStatus } from '@ui/components/viewport/telemetryFormat';

describe('10.6 review #10: viewport telemetry idle & frame-time display', () => {
  it('shows IDLE with neutral state when render-on-demand is idle even if last FPS was low', () => {
    const res = formatTelemetryStatus({ fps: 22, frameTimeMs: 45.4 }, true);
    expect(res.state).toBe('idle');
    expect(res.label).toBe('IDLE');
  });

  it('shows IDLE when fps is 0', () => {
    const res = formatTelemetryStatus({ fps: 0, frameTimeMs: 0 }, false);
    expect(res.state).toBe('idle');
    expect(res.label).toBe('IDLE');
  });

  it('shows FPS + frame time in ms when actively rendering (ok vs warn threshold)', () => {
    const fast = formatTelemetryStatus({ fps: 128, frameTimeMs: 7.82 }, false);
    expect(fast.state).toBe('ok');
    expect(fast.label).toBe('128 FPS (7.8 ms)');

    const slow = formatTelemetryStatus({ fps: 30, frameTimeMs: 33.3 }, false);
    expect(slow.state).toBe('warn');
    expect(slow.label).toBe('30 FPS (33.3 ms)');
  });
});
