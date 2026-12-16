/**
 * BL-077 review (Gemini F-01): on WebGL 2, `waitGpuIdle` must let pending tasks run (tile fetch
 * replies arrive as tasks). Before the fix it resolved as a microtask after the synchronous
 * `gl.finish()`, so the bench's frame loop never let a reply in.
 */
import { describe, expect, it } from 'vitest';
import { ViewportEngine } from '../src/engine/viewportEngine';
import { yieldToEventLoop } from '../src/engine/yieldToEventLoop';

/** Posts a task now; `ran()` says whether it has run. */
function pendingTask() {
  let ran = false;
  const ch = new MessageChannel();
  ch.port1.onmessage = () => {
    ran = true;
    ch.port1.close();
  };
  ch.port2.postMessage(null);
  return () => ran;
}

describe('BL-077 review: waitGpuIdle yields to pending tasks', () => {
  it('yieldToEventLoop resolves after a task posted before it', async () => {
    const ran = pendingTask();
    await yieldToEventLoop();
    expect(ran()).toBe(true);
  });

  it('on WebGL 2, a task posted before the wait has run when it resolves, after finish()', async () => {
    let finished = 0;
    const fakeEngine = { webgpu: null, webgl2: { finish: () => { finished += 1; } } };
    const ran = pendingTask();
    await ViewportEngine.prototype.waitGpuIdle.call(fakeEngine as unknown as ViewportEngine);
    expect(finished).toBe(1);
    expect(ran()).toBe(true);
  });

  it('a chain of settled awaits alone does not let the task in (what the bench loop did)', async () => {
    const ran = pendingTask();
    for (let i = 0; i < 100; ++i) await Promise.resolve();
    expect(ran()).toBe(false);
    await yieldToEventLoop();
    expect(ran()).toBe(true);
  });
});
