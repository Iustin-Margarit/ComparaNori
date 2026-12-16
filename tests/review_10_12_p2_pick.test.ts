/**
 * 10.12 P2-8: the double-click pivot (and the paint brush) used to go through the same pick as
 * the Pick tool, so they replaced the user's last picked point in the Pick panel and the marker.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { pickPointAtCssPixelAction, registerViewportEngine } from '@ui/actions/workspaceActions';
import { CadCamera } from '@engine/camera/cadCamera';
import type { OctreeMeta } from '@shared/ipc';
import type { ViewportEngine } from '../src/engine/viewportEngine';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const meta: OctreeMeta = {
  octreeId: 2,
  name: 'oct',
  sourcePath: '',
  totalPoints: 10,
  nodeCount: 1,
  maxDepth: 0,
  payloadBytes: 200,
  localBounds: bounds,
  rootSize: 1,
  scalarMin: 0,
  scalarMax: 1,
  hasRgb: false,
  hasIntensity: false,
  isMmapBacked: false,
  globalShift: [0, 0, 0],
  nodes: [],
};

function hitAt(x: number) {
  return {
    hit: true,
    rayT: 5,
    worldXyz: [x, 0, 0],
    globalXyz: [x, 0, 0],
    localXyz: [x, 0, 0],
    rgb: [0, 0, 0],
    hasRgb: false,
    scalar: 0,
  };
}

describe('10.12 P2-8: pivot and brush picks leave the Pick tool result alone', () => {
  let nextX = 1;
  beforeEach(() => {
    useSceneStore.getState().addPointCloudEntity({ name: 'c', cloudId: 1, octreeMeta: meta, recordUndo: false });
    registerViewportEngine({
      camera: new CadCamera(),
      getCanvasCssSize: () => ({ width: 800, height: 600 }),
      sampleDepthHintT: async () => null,
    } as unknown as ViewportEngine);
    vi.stubGlobal('window', { cnori: { pickPointOctree: async () => hitAt(nextX++) } });
  });

  afterEach(() => {
    registerViewportEngine(null);
    vi.unstubAllGlobals();
    useToolStore.getState().setLastPickHit(null);
  });

  it('a normal pick records lastPickHit; recordPick:false returns the hit without recording it', async () => {
    const first = await pickPointAtCssPixelAction(400, 300);
    expect(first?.worldXyz[0]).toBe(1);
    expect(useToolStore.getState().lastPickHit?.worldXyz[0]).toBe(1);

    const pivot = await pickPointAtCssPixelAction(400, 300, { recordPick: false });
    expect(pivot?.worldXyz[0]).toBe(2);
    expect(useToolStore.getState().lastPickHit?.worldXyz[0]).toBe(1);
  });

  it('quiet picks that miss log nothing', async () => {
    vi.stubGlobal('window', { cnori: { pickPointOctree: async () => ({ hit: false }) } });
    const before = useSceneStore.getState().logs.length;
    expect(await pickPointAtCssPixelAction(10, 10, { recordPick: false, quiet: true })).toBeNull();
    expect(useSceneStore.getState().logs.length).toBe(before);
    expect(await pickPointAtCssPixelAction(10, 10)).toBeNull();
    expect(useSceneStore.getState().logs.length).toBe(before + 1);
  });
});
