/**
 * Keeps the picture close to the mouse when the GPU is slower than the screen.
 *
 * A graphics card slows its clock after about two seconds of rest, and the first frames of the next
 * movement then take 30 to 100 ms each. Without a limit they queue up, and the view trails the
 * mouse by several frames. The pacer
 *  - lets at most `MAX_FRAMES_IN_FLIGHT` frames wait for the GPU (the next one is skipped, so the
 *    one after it shows the newest camera), and
 *  - lowers the share of points drawn while the view moves, from measured GPU time, and gives it
 *    back as soon as there is room. A view at rest is always drawn in full.
 */
export const MAX_FRAMES_IN_FLIGHT = 2;
/** A frame that takes longer than this lowers the detail (60 FPS is 16.7 ms). */
export const SLOW_FRAME_MS = 15;
/** The GPU time a lowered detail aims for; it also grows back only while it would stay under it. */
export const TARGET_FRAME_MS = 12;
export const MIN_DETAIL = 0.12;
const GROW = 1.25;
/** A frame not reported back for this long no longer holds the next one up (lost device). */
const STUCK_MS = 1000;

export class FramePacer {
  /** Share of the point budget to draw while the view moves (MIN_DETAIL to 1). */
  detail = 1;
  /** GPU time of the last finished frame (ms). */
  lastGpuMs = 0;
  /** Animation ticks that were skipped because the GPU was behind. */
  heldBack = 0;
  private inFlight: number[] = [];
  private lastEnd = 0;

  /** True when another frame would only wait in line. */
  busy(now: number): boolean {
    if (this.inFlight.length > 0 && now - this.inFlight[0] > STUCK_MS) this.inFlight = [];
    if (this.inFlight.length < MAX_FRAMES_IN_FLIGHT) return false;
    this.heldBack += 1;
    return true;
  }

  /** A frame went to the GPU; `done` resolves when the GPU has finished it. */
  submitted(now: number, done: Promise<unknown>, clock: () => number = () => performance.now()): void {
    this.inFlight.push(now);
    const end = (): void => this.finished(now, clock());
    done.then(end, end);
  }

  private finished(submittedAt: number, now: number): void {
    const at = this.inFlight.indexOf(submittedAt);
    if (at < 0) return; // given up on
    this.inFlight.splice(at, 1);
    // The GPU works on one frame at a time: this one started when the one before it was done.
    this.lastGpuMs = now - Math.max(submittedAt, this.lastEnd);
    this.lastEnd = now;
    if (this.lastGpuMs > SLOW_FRAME_MS) {
      this.detail = Math.max(MIN_DETAIL, this.detail * Math.max(0.35, TARGET_FRAME_MS / this.lastGpuMs));
    } else if (this.lastGpuMs * GROW < TARGET_FRAME_MS) {
      this.detail = Math.min(1, this.detail * GROW);
    }
  }
}
