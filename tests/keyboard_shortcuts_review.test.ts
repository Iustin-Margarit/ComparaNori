import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { FlyKeyState } from '../src/engine/camera/flyKeys';
import { CadCamera } from '../src/engine/camera/cadCamera';
import { ViewportEngine } from '../src/engine/viewportEngine';
import { registerViewportEngine } from '../src/ui/actions/workspaceActions';
import { handleAppKeyDown, type KeyEventLike } from '../src/ui/shortcuts';
import { useSceneStore } from '../src/ui/stores/sceneStore';
import { useUiPrefsStore } from '../src/ui/stores/uiPrefsStore';

function makeKeyEvent(
  key: string,
  opts: Partial<{
    ctrlKey: boolean;
    metaKey: boolean;
    shiftKey: boolean;
    altKey: boolean;
    targetTag: string;
  }> = {}
): KeyEventLike & { prevented: boolean } {
  let prevented = false;
  const target = opts.targetTag
    ? ({ tagName: opts.targetTag, isContentEditable: false } as unknown as EventTarget)
    : null;
  return {
    key,
    ctrlKey: Boolean(opts.ctrlKey),
    metaKey: Boolean(opts.metaKey),
    shiftKey: Boolean(opts.shiftKey),
    altKey: Boolean(opts.altKey),
    target,
    preventDefault() {
      prevented = true;
    },
    get prevented() {
      return prevented;
    },
  };
}

/**
 * Instantiates a minimal ViewportEngine-shaped instance inheriting ViewportEngine's real `onKeyDown`
 * and camera methods (no WebGPU/WebGL2 DOM required) so dispatching a key runs BOTH App's handler
 * and the engine's listener — catching double-handling regressions immediately.
 */
function createEngineHarness() {
  const camera = new CadCamera();
  const fitCalls: Array<readonly string[] | undefined> = [];
  const toggleCalls: string[] = [];
  const viewCalls: string[] = [];

  // Grab ViewportEngine's real onKeyDown via prototype construction trick (private arrow field):
  const stubCanvas = {
    addEventListener: () => {},
    removeEventListener: () => {},
    clientWidth: 800,
    clientHeight: 600,
    width: 800,
    height: 600,
  };
  const winListeners: Array<(e: KeyboardEvent) => void> = [];
  const prevWin = (globalThis as Record<string, unknown>).window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCaf = globalThis.cancelAnimationFrame;

  (globalThis as Record<string, unknown>).window = {
    addEventListener(type: string, fn: (e: KeyboardEvent) => void) {
      if (type === 'keydown') winListeners.push(fn);
    },
    removeEventListener() {},
    dispatchEvent() {
      return true;
    },
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};

  // Construct real ViewportEngine with null renderers (hits attachInputListeners -> registers real onKeyDown).
  const Ctor = ViewportEngine as unknown as new (...args: unknown[]) => ViewportEngine;
  const engine = new Ctor(
    stubCanvas,
    null,
    null,
    async () => ({
      payload: new Uint8Array(0),
      byteOffsets: new Uint32Array(0),
      pointCounts: new Uint32Array(0),
      quant: new Float32Array(0),
    }),
    {
      rasterizerMode: 'webgl2',
      pointSize: 2,
      edlEnabled: true,
      edlStrength: 1,
      colorMode: 'auto',
      colorRamp: 'bgyr',
      pointBudget: 1_000_000,
    },
    64 * 1024 * 1024
  );

  // Spy on real engine methods while letting them update engine.camera.
  const origFit = engine.fitToEntities.bind(engine);
  engine.fitToEntities = (ids?: readonly string[]) => {
    fitCalls.push(ids);
    origFit(ids);
  };
  const origToggle = engine.toggleProjection.bind(engine);
  engine.toggleProjection = () => {
    const next = origToggle();
    toggleCalls.push(next);
    return next;
  };
  const origStdView = engine.setStandardView.bind(engine);
  engine.setStandardView = (v) => {
    viewCalls.push(v);
    origStdView(v);
  };

  const dispatchKey = (ev: KeyEventLike) => {
    handleAppKeyDown(ev);
    for (const l of winListeners) l(ev as unknown as KeyboardEvent);
  };

  const cleanup = () => {
    engine.dispose();
    registerViewportEngine(null);
    (globalThis as Record<string, unknown>).window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCaf;
  };

  // Expose the engine's held fly keys for the WASD assertion (10.12: FlyKeyState).
  const flyKeys = (engine as unknown as { flyKeys: FlyKeyState }).flyKeys;
  const engineKeysDown = { has: (k: string) => flyKeys.isHeld(k) };

  return { engine, camera: engine.camera ?? camera, fitCalls, toggleCalls, viewCalls, engineKeysDown, dispatchKey, cleanup };
}

describe('10.8 review #1 & #3 — single-owner keyboard shortcuts & Tab focus preservation', () => {
  let harness: ReturnType<typeof createEngineHarness>;

  beforeEach(() => {
    useSceneStore.setState({
      entities: {
        'sel-entity-1': {
          id: 'sel-entity-1',
          name: 'Scan_A',
          kind: 'pointcloud',
          parentId: null,
          visible: true,
          expanded: true,
          cloudId: 1,
          cloudSummary: null,
          octreeMeta: null,
          labels: [],
          transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          display: {
            colorMode: 'auto',
            colorRamp: 'bgyr',
            scalarDisplayMin: 0,
            scalarDisplayMax: 1,
            hideOutsideScalarRange: false,
            uniformColor: [1, 1, 1],
          },
        },
      },
      rootOrder: ['sel-entity-1'],
      selectedIds: ['sel-entity-1'],
      projection: 'perspective',
      commandPaletteOpen: false,
      transformModalOpen: false,
    });
    useUiPrefsStore.setState({ zenMode: false, settingsOpen: false });
    harness = createEngineHarness();
    registerViewportEngine(harness.engine);
  });

  afterEach(() => {
    harness.cleanup();
  });

  it('#1: P toggles projection exactly once and keeps store projection equal to camera projection', () => {
    expect(useSceneStore.getState().projection).toBe('perspective');
    expect(harness.engine.camera.projection).toBe('perspective');

    harness.dispatchKey(makeKeyEvent('p'));

    expect(harness.toggleCalls).toEqual(['orthographic']);
    expect(harness.engine.camera.projection).toBe('orthographic');
    expect(useSceneStore.getState().projection).toBe('orthographic');

    harness.dispatchKey(makeKeyEvent('p'));

    expect(harness.toggleCalls).toEqual(['orthographic', 'perspective']);
    expect(harness.engine.camera.projection).toBe('perspective');
    expect(useSceneStore.getState().projection).toBe('perspective');
  });

  it('#1: digits 1..6 and F invoke exactly one camera change matching Settings/HUD', () => {
    harness.dispatchKey(makeKeyEvent('1'));
    expect(harness.viewCalls).toEqual(['iso']);
    expect(harness.engine.camera.yaw).toBeCloseTo(-Math.PI * 0.25, 4);
    expect(harness.engine.camera.pitch).toBeCloseTo(0.52, 4);

    harness.dispatchKey(makeKeyEvent('3'));
    expect(harness.viewCalls).toEqual(['iso', 'front']);
    expect(harness.engine.camera.yaw).toBeCloseTo(-Math.PI * 0.5, 4);
    expect(harness.engine.camera.pitch).toBeCloseTo(0, 4);

    harness.dispatchKey(makeKeyEvent('f'));
    expect(harness.fitCalls).toEqual([['sel-entity-1']]);

    // WASD/QE fly keys still work inside ViewportEngine.
    harness.dispatchKey(makeKeyEvent('w'));
    expect(harness.engineKeysDown.has('w')).toBe(true);
    expect(harness.engineKeysDown.has('f')).toBe(false);
    expect(harness.engineKeysDown.has('p')).toBe(false);
  });

  it('#3: Tab on a focused button never toggles Zen Mode or prevents default; F11 and Ctrl+Shift+F do', () => {
    const tabEv = makeKeyEvent('Tab', { targetTag: 'BUTTON' });
    const handled = handleAppKeyDown(tabEv);
    expect(handled).toBe(false);
    expect(tabEv.prevented).toBe(false);
    expect(useUiPrefsStore.getState().zenMode).toBe(false);

    const f11Ev = makeKeyEvent('F11', { targetTag: 'BUTTON' });
    expect(handleAppKeyDown(f11Ev)).toBe(true);
    expect(f11Ev.prevented).toBe(true);
    expect(useUiPrefsStore.getState().zenMode).toBe(true);

    const csfEv = makeKeyEvent('f', { ctrlKey: true, shiftKey: true, targetTag: 'BUTTON' });
    expect(handleAppKeyDown(csfEv)).toBe(true);
    expect(useUiPrefsStore.getState().zenMode).toBe(false);
  });
});
