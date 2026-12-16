/**
 * H-20: what to do after a GPU device loss. A single loss (driver update, TDR, GPU switch) is
 * recovered by re-creating the renderer on WebGPU; repeated losses in a short window mean the
 * driver cannot sustain it, so the viewport falls back to WebGL 2 instead of looping.
 */
export class DeviceLossPolicy {
  private readonly times: number[] = [];

  constructor(
    private readonly maxLosses = 3,
    private readonly windowMs = 60_000
  ) {}

  record(nowMs: number): 'reinit' | 'fallback' {
    this.times.push(nowMs);
    while (this.times.length > 0 && this.times[0] < nowMs - this.windowMs) this.times.shift();
    return this.times.length >= this.maxLosses ? 'fallback' : 'reinit';
  }
}
