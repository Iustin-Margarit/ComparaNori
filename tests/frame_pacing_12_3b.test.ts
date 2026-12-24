/** Phase 12.3b: the first frames after a rest, resting loops, and the depth read for zooming. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { FramePacer, MAX_FRAMES_IN_FLIGHT, MIN_DETAIL } from '@engine/framePacer';
import { FrameScheduler } from '@engine/frameScheduler';
import { startIdleLoop, wakeLoops } from '@engine/idleLoop';
import { ViewportEngine } from '@engine/viewportEngine';
import { nearestDrawnDepth } from '@engine/webgpu/nearestDepth';

/** A GPU that needs `ms(n)` for frame n, and a screen that asks for a frame every 10 ms. */
function simulate(pacer: FramePacer) {
  let now = 0;
  let clock = 0;
  let gpuFree = 0;
  let pending: Array<{ at: number; end: () => void }> = [];
  return async (ticks: number, ms: (n: number, detail: number) => number): Promise<number[]> => {
    const lag: number[] = [];
    for (let t = 0, n = 0; t < ticks; ++t, now += 10) {
      for (const p of pending.filter((x) => x.at <= now)) {
        clock = p.at;
        p.end();
        await Promise.resolve();
        await Promise.resolve();
      }
      pending = pending.filter((x) => x.at > now);
      if (pacer.busy(now)) continue;
      gpuFree = Math.max(now, gpuFree) + ms(n++, pacer.detail);
      lag.push(gpuFree - now);
      const at = gpuFree;
      pacer.submitted(now, new Promise<void>((end) => pending.push({ at, end })), () => clock);
    }
    return lag;
  };
}

describe('frame pacing', () => {
  /** As measured on an RTX 3050 after a rest, zoomed in: 45 ms per frame, normal after 12 frames. */
  const waking = (n: number, detail: number) => (n < 12 ? 10 + 35 * detail : 6);

  it('frames do not pile up while the graphics card wakes up', async () => {
    const lag = await simulate(new FramePacer())(60, waking);
    expect(Math.max(...lag)).toBeLessThanOrEqual(90); // two frames; without a limit it was over 240 ms
    expect(lag.at(-1)).toBeLessThan(10);
  });

  it('gives all the detail back once the card is fast again', async () => {
    const pacer = new FramePacer();
    const run = simulate(pacer);
    await run(14, waking);
    expect(pacer.detail).toBeLessThan(0.6);
    await run(60, () => 6);
    expect(pacer.detail).toBe(1);
  });

  it('keeps full detail on a card that keeps up, and a steady share on one that cannot', async () => {
    const fast = new FramePacer();
    await simulate(fast)(60, () => 12);
    expect(fast.detail).toBe(1);

    const slow = new FramePacer();
    const run = simulate(slow);
    await run(60, (_n, detail) => 6 + 40 * detail);
    const settled = slow.detail;
    await run(60, (_n, detail) => 6 + 40 * detail);
    expect(slow.detail).toBe(settled); // no swinging
    expect(slow.detail).toBeGreaterThanOrEqual(MIN_DETAIL);
    expect(slow.lastGpuMs).toBeLessThanOrEqual(15);
  });

  it('a lost graphics device does not stop the picture for good', () => {
    const pacer = new FramePacer();
    for (let i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) pacer.submitted(i, new Promise(() => {}));
    expect(pacer.busy(100)).toBe(true);
    expect(pacer.busy(1200)).toBe(false);
  });

  it('the scheduler tells a moving view from new content', () => {
    const s = new FrameScheduler();
    const woken = vi.fn();
    s.onInvalidate = woken;
    s.shouldRender([1, 2], false);
    expect(s.shouldRender([1, 2], false)).toBe(false);
    s.invalidate();
    expect(woken).toHaveBeenCalledTimes(1);
    expect(s.shouldRender([1, 2], false)).toBe(true);
    expect(s.viewChanged).toBe(false);
    s.shouldRender([1, 3], false);
    expect(s.viewChanged).toBe(true);
  });
});

describe('BL-096: loops rest while nothing happens', () => {
  let now = 0;
  let frames: Array<(t: number) => void> = [];
  const handlers = new Map<string, () => void>();
  const refresh = () => {
    now += 10;
    vi.advanceTimersByTime(10);
    const due = frames;
    frames = [];
    for (const f of due) f(now);
  };

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    now = 0;
    frames = [];
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    vi.stubGlobal('requestAnimationFrame', (f: (t: number) => void) => frames.push(f));
    vi.stubGlobal('cancelAnimationFrame', () => {});
    vi.stubGlobal('window', {
      addEventListener: (ev: string, f: () => void) => handlers.set(ev, f),
      removeEventListener: (ev: string) => handlers.delete(ev),
    });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('looks a few times per second at rest, and at once when the mouse moves', () => {
    let ticks = 0;
    let busy = true;
    const stop = startIdleLoop(() => (ticks++, busy));
    for (let i = 0; i < 100; ++i) refresh();
    expect(ticks).toBe(100); // drawing: every refresh

    busy = false;
    for (let i = 0; i < 100; ++i) refresh();
    ticks = 0;
    for (let i = 0; i < 100; ++i) refresh();
    expect(ticks).toBeGreaterThan(4);
    expect(ticks).toBeLessThan(12); // it was 100

    refresh();
    ticks = 0;
    handlers.get('mousemove')!();
    refresh();
    expect(ticks).toBe(1);
    wakeLoops(); // while it runs: no second loop
    refresh();
    expect(ticks).toBe(2);

    stop();
    refresh();
    expect(ticks).toBe(2);
    expect(handlers.size).toBe(0);
  });
});

describe('BL-097: zooming toward a thin cloud', () => {
  const E = NaN; // nothing drawn there
  it('takes the drawn pixel nearest to the pointer, and the front one of two', () => {
    expect(nearestDrawnDepth(new Float32Array([E, E, E, E, E, E, E, E, 0.5]), 3, 1, 1)).toBeCloseTo(0.5);
    expect(nearestDrawnDepth(new Float32Array([0.2, E, E, E, 0.9, E, E, E, E]), 3, 1, 1)).toBeCloseTo(0.9);
    expect(nearestDrawnDepth(new Float32Array([E, 0.7, E, 0.4, E, E, E, E, E]), 3, 1, 1)).toBeCloseTo(0.4);
    expect(nearestDrawnDepth(new Float32Array([E, E, E, E]), 2, 0, 0)).toBeNull();
  });

  it('reads the empty value of the depth buffer as empty', () => {
    expect(nearestDrawnDepth(new Float32Array(new Uint32Array([0xffffffff]).buffer), 1, 0, 0)).toBeNull();
  });
});

describe('a mouse button released where the window cannot see it', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('stops turning the view at the next move', () => {
    const listeners: Array<[string, (e: unknown) => void]> = [];
    const fire = (name: string, e: unknown) => listeners.forEach(([n, f]) => n === name && f(e));
    const target = (name: string) => ({
      addEventListener: (ev: string, f: (e: unknown) => void) => listeners.push([`${name}.${ev}`, f]),
      removeEventListener: () => {},
    });
    vi.stubGlobal('window', target('window'));
    vi.stubGlobal('requestAnimationFrame', () => 1);
    vi.stubGlobal('cancelAnimationFrame', () => {});
    const canvas = { ...target('canvas'), clientWidth: 800, clientHeight: 600, width: 800, height: 600 };
    // The constructor is private: the app goes through `create`, which needs a graphics card.
    const engine = Reflect.construct(ViewportEngine, [canvas, null, null, () => Promise.reject(new Error('unused')), {}, 1 << 20]) as ViewportEngine;
    const orbit = vi.spyOn(engine.camera, 'orbit');
    const move = (clientX: number, buttons: number) => {
      fire('window.mousemove', { clientX, clientY: 100, buttons });
      return orbit.mock.calls.length;
    };

    fire('canvas.mousedown', { clientX: 100, clientY: 100, button: 0, shiftKey: false });
    expect(move(140, 1)).toBe(1);
    expect(move(400, 0)).toBe(1); // no button held any more
    expect(move(500, 1)).toBe(1); // a button pressed elsewhere does not bring the drag back
  });
});
