export interface TelemetryStatusDisplay {
  state: 'idle' | 'ok' | 'warn';
  label: string;
}

/**
 * 10.6 review #10: formats viewport FPS / frame-time telemetry without leaving a stale amber FPS
 * readout on screen once render-on-demand enters idle.
 */
export function formatTelemetryStatus(
  stats: { fps: number; frameTimeMs: number },
  isIdle: boolean
): TelemetryStatusDisplay {
  if (isIdle || stats.fps <= 0) {
    return { state: 'idle', label: 'IDLE' };
  }
  const ms = Number.isFinite(stats.frameTimeMs) && stats.frameTimeMs > 0
    ? stats.frameTimeMs.toFixed(1)
    : (1000 / Math.max(stats.fps, 1)).toFixed(1);
  return {
    state: stats.fps < 50 ? 'warn' : 'ok',
    label: `${stats.fps} FPS (${ms} ms)`,
  };
}
