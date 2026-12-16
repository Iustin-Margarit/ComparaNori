/** Frame budget for 60 FPS, in ms. */
export const FRAME_BUDGET_MS = 16.6;

export interface FrameTimeSummary {
  median: number;
  p90: number;
  max: number;
  /** Frames over FRAME_BUDGET_MS. */
  overBudget: number;
}

/**
 * Median, 90th percentile and maximum of frame times, rounded to 0.01 ms. A quantile q is
 * `sorted[floor(q * n)]`, the rule the H-29 / BL-042 rows used, so old and new rows compare.
 */
export function summarizeFrameTimes(times: readonly number[]): FrameTimeSummary {
  if (times.length === 0) return { median: 0, p90: 0, max: 0, overBudget: 0 };
  const s = [...times].sort((a, b) => a - b);
  const at = (q: number) => s[Math.min(s.length - 1, Math.floor(q * s.length))];
  const r = (v: number) => Math.round(v * 100) / 100;
  return {
    median: r(at(0.5)),
    p90: r(at(0.9)),
    max: r(s[s.length - 1]),
    overBudget: s.filter((t) => t > FRAME_BUDGET_MS).length,
  };
}
