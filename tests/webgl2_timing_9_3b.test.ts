import { describe, expect, it } from 'vitest';
import { WebGl2PointRenderer } from '../src/engine/webgl2/webgl2PointRenderer';
import { getViewportReadyEpochMs, markViewportReady } from '../src/ui/actions/workspaceActions';

describe('9.3b / BL-090: WebGL 2 frame timing waits for the draw', () => {
  it('finish() reads one pixel of the frame back after gl.finish()', () => {
    const calls: string[] = [];
    const gl = {
      FRAMEBUFFER: 0x8d40,
      RGBA: 0x1908,
      UNSIGNED_BYTE: 0x1401,
      finish: () => calls.push('finish'),
      bindFramebuffer: (_t: number, fb: unknown) => calls.push(`bind:${fb === null ? 'default' : 'fbo'}`),
      readPixels: (x: number, y: number, w: number, h: number, _f: number, _t: number, dst: Uint8Array) =>
        calls.push(`read:${x},${y},${w}x${h}:${dst.length}`),
    };
    const self = { gl, finishPixel: new Uint8Array(4) };
    (WebGl2PointRenderer.prototype.finish as (this: unknown) => void).call(self);
    // `gl.finish()` alone returned before the draw ran on SwiftShader (0.1–0.2 ms for 1.4M points).
    expect(calls).toEqual(['finish', 'bind:default', 'read:0,0,1x1:4']);
  });
});

describe('9.3b: the cold-start mark', () => {
  it('is set once, at the first frame, and later frames do not move it', async () => {
    expect(getViewportReadyEpochMs()).toBeNull();
    const before = performance.timeOrigin + performance.now();
    markViewportReady();
    const first = getViewportReadyEpochMs();
    expect(first).not.toBeNull();
    expect(first!).toBeGreaterThanOrEqual(before - 1);
    await new Promise((r) => setTimeout(r, 5));
    markViewportReady();
    expect(getViewportReadyEpochMs()).toBe(first);
  });
});
