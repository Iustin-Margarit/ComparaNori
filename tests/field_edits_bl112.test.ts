/**
 * BL-112: the display follows a scalar field that an operator writes again. The octree tiles hold a
 * copy of the shown field, so re-running the calculator with the same output name kept the old
 * values on screen. BL-085: the rebuild belongs to the job, and a failed or cancelled one leaves
 * scene and engine on the same version.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { setRestoreCloudVersion } from '@ui/actions/cloudEdits';
import {
  computeGeomFeaturesSelectedAction,
  estimateNormalsSelectedAction,
  evalSfCalcSelectedAction,
} from '@ui/actions/workspaceActions';
import { runCompareAction } from '@ui/actions/compareActions';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };

function meta(octreeId: number, scalarName: string, scalarMax = 1): OctreeMeta {
  return {
    octreeId,
    name: 'c',
    sourcePath: '',
    totalPoints: 10,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 200,
    localBounds: bounds,
    rootSize: 1,
    scalarMin: 0,
    scalarMax,
    scalarName,
    hasRgb: false,
    hasIntensity: true,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

const summary = (version: number, fields: string[], id = 1): CloudSummary =>
  ({
    id,
    name: 'c',
    sourcePath: '',
    pointCount: 10,
    version,
    hasIntensity: true,
    hasLabels: false,
    scalarFieldNames: fields,
    globalShift: [0, 0, 0],
    localBounds: bounds,
  }) as unknown as CloudSummary;

const scene = () => useSceneStore.getState();
let engine: Record<string, (...args: never[]) => unknown>;
let builds: Array<string | undefined>;
let restored: number[];
let eid = '';

/** A cloud at version 1 with the field "Calc", its tiles carrying `shown`. */
function addCloud(shown: string): void {
  eid = scene().addPointCloudEntity({
    name: 'c',
    cloudId: 1,
    octreeMeta: meta(100, shown),
    cloudSummary: summary(1, ['Calc', 'Roughness']),
    recordUndo: false,
  });
}

beforeEach(() => {
  scene().resetStore();
  useJobStore.setState({ jobs: [] });
  builds = [];
  restored = [];
  let oct = 200;
  engine = {
    bindNextCall: () => {},
    buildOctree: async (_id: never, o?: { scalarField?: string }) => {
      builds.push(o?.scalarField);
      return { meta: meta(oct++, o?.scalarField || 'Intensity', 42), elapsedMs: 1 };
    },
    restoreCloudVersion: async (_id: never, v: never) => {
      restored.push(v);
      return summary(v, ['Calc', 'Roughness']);
    },
    evaluateSfExpression: async (_id: never, _e: never, name: never) => ({
      cloud: summary(2, ['Calc', 'Roughness']),
      fieldName: name,
      min: 0,
      max: 42,
      elapsedMs: 1,
    }),
  };
  vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
  setRestoreCloudVersion(null);
});

afterEach(() => {
  vi.unstubAllGlobals();
  scene().resetStore();
});

describe('BL-112: recomputed scalar fields', () => {
  it('the calculator rebuilds the tiles when it overwrites the field on screen, as one undo step', async () => {
    addCloud('Calc');
    await evalSfCalcSelectedAction('Z * 42', 'Calc');
    expect(builds).toEqual(['Calc']);
    const e = scene().entities[eid];
    expect(e.octreeMeta?.octreeId).toBe(200);
    expect(e.cloudSummary?.version).toBe(2);
    expect(e.display.colorMode).toBe('scalar');
    expect(e.display.scalarDisplayMax).toBe(42);
    expect(useJobStore.getState().jobs.map((j) => j.status)).toEqual(['done']);

    // Undo the display change, then the edit: data and tiles go back together.
    useHistoryStore.getState().undo();
    useHistoryStore.getState().undo();
    expect(scene().entities[eid].cloudSummary?.version).toBe(1);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(100);
  });

  it('writing a field that is not on screen needs one build, to show it', async () => {
    addCloud('Intensity');
    await evalSfCalcSelectedAction('Z * 42', 'Calc');
    expect(builds).toEqual(['Calc']);
    expect(scene().entities[eid].octreeMeta?.scalarName).toBe('Calc');
  });

  it('features: a recomputed one on screen is replaced, the first new one is shown, in one build', async () => {
    addCloud('Roughness');
    engine.computeGeometricFeatures = async () => ({
      cloud: summary(2, ['Calc', 'Roughness', 'Planarity']),
      createdFields: ['Planarity', 'Roughness'],
      elapsedMs: 1,
    });
    await computeGeomFeaturesSelectedAction(0.5, 3);
    expect(builds).toEqual(['Planarity']);
    expect(scene().entities[eid].octreeMeta?.scalarName).toBe('Planarity');
  });

  it('normals with Dip colours keep the field on screen', async () => {
    addCloud('Roughness');
    engine.estimateNormals = async () => ({ cloud: summary(2, ['Calc', 'Roughness', 'Dip (deg)']), orientedCount: 10, elapsedMs: 1 });
    await estimateNormalsSelectedAction({ model: 'plane', convertToDipHsv: true } as never);
    expect(builds).toEqual(['Roughness']);
    expect(scene().entities[eid].octreeMeta?.scalarName).toBe('Roughness');
  });
});

describe('BL-085: a rebuild that fails or is cancelled takes the edit back', () => {
  it('the calculator: engine back on version 1, scene unchanged, no undo step', async () => {
    addCloud('Calc');
    engine.buildOctree = async () => {
      throw new Error('[cancelled] octree');
    };
    await evalSfCalcSelectedAction('Z * 42', 'Calc');
    expect(restored).toEqual([1]);
    expect(scene().entities[eid].cloudSummary?.version).toBe(1);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(100);
    expect(useHistoryStore.getState().undoStack).toHaveLength(0);
    expect(useJobStore.getState().jobs.map((j) => j.status)).toEqual(['cancelled']);
  });

  it('a comparison: the octree is built inside the job, and its failure restores the cloud', async () => {
    addCloud('Intensity');
    const ref = scene().addPointCloudEntity({
      name: 'ref',
      cloudId: 9,
      octreeMeta: meta(90, 'Intensity'),
      cloudSummary: summary(1, [], 9),
      recordUndo: false,
    });
    const bound: string[] = [];
    engine.bindNextCall = (_jid: never, from: never, to: never) => void bound.push(`${from}-${to}`);
    engine.computeC2CDistance = async () => ({
      cloud: summary(2, ['Calc', 'Roughness', 'C2C_Distance']),
      primaryScalarField: 'C2C_Distance',
      scalarFieldsAdded: ['C2C_Distance'],
      mean: 0,
      stdDev: 0,
      minVal: 0,
      maxVal: 1,
      rms: 0,
      validCount: 10,
      elapsedMs: 1,
    });
    const run = () => runCompareAction({ mode: 'c2c', refEntityId: ref, compareEntityId: eid, params: {} as never });
    expect(await run()).not.toBeNull();
    expect(bound).toEqual(['0-0.8', '0.8-1']);
    expect(scene().entities[eid].octreeMeta?.scalarName).toBe('C2C_Distance');

    const { version } = scene().entities[eid].cloudSummary!;
    engine.buildOctree = async () => {
      throw new Error('out of memory');
    };
    expect(await run()).toBeNull();
    expect(restored).toEqual([version]);
  });
});
