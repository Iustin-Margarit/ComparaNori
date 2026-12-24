import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, OctreeMeta, ScalarHistogramResult } from '@shared/ipc';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { filterEntityByScalarAction } from '@ui/actions/workspaceActions';
import { runCompareAction } from '@ui/actions/compareActions';
import {
  displayModeForField,
  displayedHistogramField,
  histogramFor,
  initialHistogramField,
  resolveHistogramRange,
  type HistogramCloudLike,
} from '../src/ui/components/histogramBinding';
import { isPairRunnable, operatorClouds, resolvePair, resolveSingle } from '../src/ui/components/pairPicker';

const bounds = { minX: 0, minY: 0, minZ: -1.955, maxX: 1, maxY: 1, maxZ: 14.552, valid: true };

function meta(octreeId: number, hasIntensity = true): OctreeMeta {
  return {
    octreeId,
    name: `oct_${octreeId}`,
    sourcePath: '',
    totalPoints: 1000,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 16000,
    localBounds: bounds,
    rootSize: 1,
    scalarMin: 0.079,
    scalarMax: 1,
    hasRgb: false,
    hasIntensity,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

function summary(id: number, name: string): CloudSummary {
  return {
    id,
    name,
    pointCount: 1000,
    version: 1,
    hasLabels: false,
    hasIntensity: true,
    scalarFieldNames: [],
    globalShift: [0, 0, 0],
    localBounds: bounds,
  } as unknown as CloudSummary;
}

function hist(min: number, max: number, otsu = (min + max) / 2): ScalarHistogramResult {
  return { valid: true, min, max, mean: 0, stdDev: 0, otsuThreshold: otsu, bins: [1, 2, 3] } as unknown as ScalarHistogramResult;
}

/** sw2.ptx as the audit found it: intensity shown on the GPU at 0.079..1.0. */
const sw2: HistogramCloudLike = {
  id: 'sw2',
  display: { colorMode: 'scalar', scalarDisplayMin: 0.079, scalarDisplayMax: 1 },
  octreeMeta: { hasIntensity: true, hasRgb: false },
};

describe('10.12 P1-1: Scalar Histogram field and range always belong together', () => {
  it('knows which field the GPU shows', () => {
    expect(displayedHistogramField(sw2)).toBe('Intensity');
    expect(displayedHistogramField({ ...sw2, display: { ...sw2.display, colorMode: 'elevation' } })).toBe('Z');
    // The octree bakes Z when there is no intensity.
    expect(displayedHistogramField({ ...sw2, octreeMeta: { hasIntensity: false, hasRgb: false } })).toBe('Z');
    expect(displayedHistogramField({ ...sw2, display: { ...sw2.display, colorMode: 'rgb' } })).toBeNull();
    expect(displayModeForField('Z', sw2)).toBe('elevation');
    expect(displayModeForField('Intensity', sw2)).toBe('scalar');
    expect(displayModeForField('Dip', sw2)).toBeNull();
  });

  it('a newly selected cloud opens on the field it displays (repro: Z carried over from sw2-pc)', () => {
    expect(initialHistogramField(sw2, ['Intensity', 'Z'])).toBe('Intensity');
    expect(initialHistogramField({ ...sw2, display: { ...sw2.display, colorMode: 'rgb' } }, ['Intensity', 'Z'])).toBe(
      'Intensity'
    );
  });

  it('a field the GPU does not show never takes the display range (the audit repro)', () => {
    // Before: Field = Z with the sliders on the intensity display range 0.079..1.0, so Extract
    // cut a Z-slab [0.079, 1.0] (64,930 of 665k points). Now the range is Z's own.
    const z = resolveHistogramRange(sw2, 'Z', hist(-1.955, 14.552), null);
    expect(z.linked).toBe(false);
    expect(z.range).toEqual({ min: -1.955, max: 14.552 });
    // Until the Z histogram arrives the range is unknown (Extract is disabled), never borrowed.
    expect(resolveHistogramRange(sw2, 'Z', null, null).range).toBeNull();
    // A local range only counts for the cloud and field it was set on.
    expect(resolveHistogramRange(sw2, 'Z', hist(-1.955, 14.552), { entityId: 'sw2', field: 'Intensity', min: 0.2, max: 0.3 }).range).toEqual({
      min: -1.955,
      max: 14.552,
    });
    expect(resolveHistogramRange(sw2, 'Z', hist(-1.955, 14.552), { entityId: 'sw2', field: 'Z', min: 2, max: 1 }).range).toEqual({
      min: 1,
      max: 2,
    });
  });

  it('the displayed field drives the GPU range (live preview)', () => {
    const r = resolveHistogramRange(sw2, 'Intensity', hist(0.079, 1), null);
    expect(r.linked).toBe(true);
    expect(r.range).toEqual({ min: 0.079, max: 1 });
  });

  it('a histogram never counts for another cloud or field', () => {
    const keyed = { entityId: 'sw2', cloudId: 7, version: 1, field: 'Z', result: hist(-1, 1) };
    expect(histogramFor(keyed, 'sw2', 7, 1, 'Z')).not.toBeNull();
    expect(histogramFor(keyed, 'sw2', 7, 1, 'Intensity')).toBeNull();
    expect(histogramFor(keyed, 'other', 7, 1, 'Z')).toBeNull();
    expect(histogramFor(keyed, 'sw2', 8, 1, 'Z')).toBeNull();
    // BL-112: a re-run SF calculation, a baked transform, undo and redo change the values.
    expect(histogramFor(keyed, 'sw2', 7, 2, 'Z')).toBeNull();
    expect(histogramFor({ ...keyed, result: { ...hist(0, 1), valid: false } }, 'sw2', 7, 1, 'Z')).toBeNull();
  });
});

describe('10.12 P1-2: hidden clouds are never compared, filtered or offered', () => {
  const engineCalls: string[] = [];

  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useJobStore.setState({ jobs: [] });
    engineCalls.length = 0;
    vi.stubGlobal('window', {
      cnori: new Proxy(
        {},
        {
          get: (_t, key: string) => (..._args: unknown[]) => {
            engineCalls.push(key);
            return Promise.resolve({});
          },
        }
      ),
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    useSceneStore.getState().resetStore();
    useJobStore.setState({ jobs: [] });
  });

  function addCloud(n: number): string {
    return useSceneStore.getState().addPointCloudEntity({
      name: `c${n}`,
      cloudId: n,
      octreeMeta: meta(100 + n),
      cloudSummary: summary(n, `c${n}`),
      recordUndo: false,
    });
  }

  it('Histogram Extract / Split refuses a hidden cloud', async () => {
    const id = addCloud(1);
    useSceneStore.getState().toggleVisibility(id);
    await filterEntityByScalarAction(id, 'Intensity', 0, 1, false);
    expect(engineCalls).toEqual([]);
    expect(useJobStore.getState().jobs).toHaveLength(0);
  });

  it('Compare refuses hidden inputs before starting a job', async () => {
    const a = addCloud(1);
    const b = addCloud(2);
    useSceneStore.getState().toggleVisibility(b);
    const res = await runCompareAction({ mode: 'c2c', refEntityId: a, compareEntityId: b, params: { localModel: 'none' } });
    expect(res).toBeNull();
    expect(engineCalls).toEqual([]);
    expect(useJobStore.getState().jobs).toHaveLength(0);
  });

  it('pickers offer only visible clouds', () => {
    const a = addCloud(1);
    const b = addCloud(2);
    const g = useSceneStore.getState().createGroup('G', [b]);
    useSceneStore.getState().toggleVisibility(g); // hide b through its parent
    expect(operatorClouds(useSceneStore.getState().entities, new Set()).map((e) => e.id)).toEqual([a]);
  });

  it('defaults follow the selection and never guess from scene order', () => {
    const ids = ['a', 'b', 'c'];
    // Three candidates, nothing selected: nothing is guessed.
    expect(resolvePair(ids, [], { ref: '', target: '' })).toEqual({ ref: '', target: '' });
    // Two selected: first = reference, second = compared.
    expect(resolvePair(ids, ['c', 'a'], { ref: '', target: '' })).toEqual({ ref: 'c', target: 'a' });
    // One selected: it is the compared side; the reference stays open while ambiguous.
    expect(resolvePair(ids, ['b'], { ref: '', target: '' })).toEqual({ ref: '', target: 'b' });
    // ...and is filled when exactly one other choice is left.
    expect(resolvePair(['a', 'b'], ['b'], { ref: '', target: '' })).toEqual({ ref: 'a', target: 'b' });
    // Exactly two candidates and no selection: unambiguous.
    expect(resolvePair(['a', 'b'], [], { ref: '', target: '' })).toEqual({ ref: 'a', target: 'b' });
    // A user choice that became hidden/deleted is dropped.
    expect(resolvePair(['a', 'b'], [], { ref: 'gone', target: 'b' })).toEqual({ ref: 'a', target: 'b' });
    expect(resolveSingle(['m1', 'm2'], [], '')).toBe('');
    expect(resolveSingle(['m1', 'm2'], ['m2'], '')).toBe('m2');
    expect(resolveSingle(['m1'], [], 'gone')).toBe('m1');
    expect(isPairRunnable({ ref: 'a', target: 'a' })).toBe(false);
    expect(isPairRunnable({ ref: '', target: 'a' })).toBe(false);
    expect(isPairRunnable({ ref: 'a', target: 'b' })).toBe(true);
  });
});
