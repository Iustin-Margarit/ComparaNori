/**
 * BL-096: an animation loop that rests. While something is drawn, or was a moment ago, it runs on
 * every screen refresh. After that it looks only a few times per second, until the user touches the
 * mouse or keyboard, or `wakeLoops` is called.
 */
const REST_AFTER_MS = 500;
const REST_CHECK_MS = 120;
const WAKE_EVENTS = ['mousemove', 'mousedown', 'mouseup', 'wheel', 'keydown', 'keyup', 'pointerdown', 'pointermove', 'resize', 'focus'] as const;

interface Loop {
  wake(): void;
}
const loops = new Set<Loop>();

/** Everything that draws runs again at the next screen refresh. */
export function wakeLoops(): void {
  for (const l of loops) l.wake();
}

/** `tick` says whether it had something to do. Returns the function that stops the loop. */
export function startIdleLoop(tick: (now: number) => boolean): () => void {
  let raf = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let lastBusy = performance.now();
  let stopped = false;

  const run = (now: number): void => {
    if (stopped) return;
    if (tick(now)) lastBusy = performance.now();
    if (stopped) return;
    if (performance.now() - lastBusy < REST_AFTER_MS) raf = requestAnimationFrame(run);
    else {
      timer = setTimeout(() => {
        timer = null;
        raf = requestAnimationFrame(run); // not run here: a hidden window draws nothing
      }, REST_CHECK_MS);
    }
  };
  const loop: Loop = {
    wake() {
      lastBusy = performance.now();
      if (timer === null) return; // running already
      clearTimeout(timer);
      timer = null;
      raf = requestAnimationFrame(run);
    },
  };

  if (loops.size === 0) for (const ev of WAKE_EVENTS) window.addEventListener(ev, wakeLoops, { capture: true, passive: true });
  loops.add(loop);
  raf = requestAnimationFrame(run);
  return () => {
    stopped = true;
    cancelAnimationFrame(raf);
    if (timer !== null) clearTimeout(timer);
    loops.delete(loop);
    if (loops.size === 0) for (const ev of WAKE_EVENTS) window.removeEventListener(ev, wakeLoops, { capture: true });
  };
}
