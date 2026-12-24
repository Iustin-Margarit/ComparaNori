/**
 * Fixes for the review of 12.1 (F-01 to F-04): recipe results and the height scale name the scene's
 * unit, and nothing lost in an engine crash is still offered or depends on who hears of it first.
 */
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import { makeStep, type PipeStep } from '@shared/pipeline/recipe';
import { runPipeline, type PipeEngine } from '@shared/pipeline/runner';
import { setCurrentUnit, type LengthUnit } from '@shared/units';
import { engineRestartedNote } from '@ui/actions/lostItemActions';
import { scalarHudTitle } from '@ui/components/histogramBinding';
import { operatorClouds, resolveVolumePair } from '@ui/components/pairPicker';
import { useLostItemsStore } from '@ui/stores/lostItems';
import { markNativeEntitiesStale } from '@ui/stores/nativeResources';
import { PipelineCache } from '@ui/stores/pipelineCache';
import { useSceneStore } from '@ui/stores/sceneStore';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const cloud = (id: number, name = `c${id}`): CloudSummary =>
  ({ id, name, sourcePath: `C:\\scans\\${name}.ptx`, version: 1, pointCount: 10, globalShift: [0, 0, 0], localBounds: bounds, scalarFieldNames: [], hasLabels: false }) as unknown as CloudSummary;

const scene = () => useSceneStore.getState();
const lostIds = () => useLostItemsStore.getState().ids;
const add = (id: number, name: string): string =>
  scene().addPointCloudEntity({
    name,
    cloudId: id,
    octreeMeta: { octreeId: id, name, sourcePath: `C:\\scans\\${name}.ptx`, localBounds: bounds, scalarMin: 0, scalarMax: 1, globalShift: [0, 0, 0], nodes: [] } as unknown as OctreeMeta,
    cloudSummary: cloud(id, name),
  });

beforeEach(() => {
  scene().resetStore();
  useLostItemsStore.setState({ ids: new Set() });
});
afterEach(() => setCurrentUnit('m'));

describe('F-01: recipe results name the unit of the scene', () => {
  let volumeUnit: unknown;
  /** Fixed answers: the texts are checked here, the numbers by the runner's own tests. */
  const engine = {
    cloneCloud: async (id: number) => cloud(id + 100),
    runIcp: async () => ({ finalRms: 0.1234, iterations: 7, cloud: null, elapsedMs: 1 }),
    computeCloudDna: async () => ({ ok: false }),
    computeVolume2d5: async (_g: unknown, _c: unknown, p: { unit?: string }) => {
      volumeUnit = p.unit;
      return { rasterId: 1, diffCloud: null, fillVolume: 2, cutVolume: 1, netVolume: 1, matchedArea: 9, elapsedMs: 1 };
    },
    removeRaster: async () => true,
  } as unknown as PipeEngine;

  const textOf = async (step: PipeStep, unit: LengthUnit): Promise<string> => {
    setCurrentUnit(unit);
    let text = '';
    const input = { cloudId: 1, version: 1, name: 'scan', shown: null };
    await runPipeline({
      steps: [step],
      input,
      refCloud: { ...input, cloudId: 2 },
      refMesh: null,
      engine: () => engine,
      cache: new PipelineCache(),
      exportPath: () => '',
      checkCancelled: () => {},
      onStep: (_s, st) => void (st.state === 'done' && (text = st.result.text)),
    });
    return text;
  };

  it('an alignment error in feet is not multiplied by 1000 and called mm', async () => {
    expect(await textOf(makeStep('icp'), 'm')).toMatch(/^RMS error 123\.40 mm .*after 7 iterations$/);
    expect(await textOf(makeStep('icp'), 'ft')).toMatch(/^RMS error 0\.123 ft .*after 7 iterations$/);
    expect(await textOf(makeStep('icp'), 'units')).toMatch(/^RMS error 0\.123 units .*after 7 iterations$/);
  });

  it('volumes and areas are in cubic and square feet', async () => {
    expect(await textOf(makeStep('volume'), 'm')).toBe('Fill 2.00 m³, cut 1.00 m³, net 1.00 m³ over 9.0 m²');
    expect(await textOf(makeStep('volume'), 'ft')).toBe('Fill 2.00 ft³, cut 1.00 ft³, net 1.00 ft³ over 9.0 ft²');
    expect(volumeUnit).toBe('ft');
  });
});

describe('F-02: the height colour scale names the unit of the scene', () => {
  it('says Z (FT) for a cloud in feet, in the 3D view and in a capture', () => {
    const c = { id: 'a', display: { colorMode: 'elevation' as const, scalarDisplayMin: 0, scalarDisplayMax: 1 }, octreeMeta: { hasIntensity: true, hasRgb: false } };
    expect(scalarHudTitle(c)).toBe('Z (M)');
    setCurrentUnit('ft');
    expect(scalarHudTitle(c)).toBe('Z (FT)');
    expect(scalarHudTitle(c, 'units')).toBe('Z (UNITS)');
  });
});

describe('F-03: panels stop offering items that a crash took', () => {
  it('a list made with the lost items the panel subscribes to is empty after the crash', () => {
    add(1, 'a');
    const { entities } = scene();
    const before = lostIds();
    markNativeEntitiesStale();
    expect(scene().entities).toBe(entities); // why a panel has to listen to the lost items as well
    expect(operatorClouds(entities, before)).toHaveLength(1);
    expect(operatorClouds(entities, lostIds())).toEqual([]);
  });

  it('the volume form lets go of a chosen cloud that is no longer offered', () => {
    const [a, b, c] = [{ id: 'a', name: 'site' }, { id: 'b', name: 'site_Ground' }, { id: 'c', name: 'later' }];
    expect(resolveVolumePair([a, b, c], { ground: '', ceil: '' })).toEqual({ ground: 'b', ceil: 'a' });
    expect(resolveVolumePair([a, b, c], { ground: 'a', ceil: 'c' })).toEqual({ ground: 'a', ceil: 'c' });
    expect(resolveVolumePair([a, b], { ground: 'c', ceil: 'c' })).toEqual({ ground: 'b', ceil: 'a' });
    expect(resolveVolumePair([], { ground: 'a', ceil: 'c' })).toEqual({ ground: '', ceil: '' });
  });

  it('every component that lists clouds or meshes to run on listens to the lost items', () => {
    const dir = path.resolve(__dirname, '../src/ui/components');
    const lists = /\b(operatorClouds|operatorMeshes|pipelineClouds|pipelineMeshes|resolvePipelineInputs|requestScene)\(/;
    const users = readdirSync(dir, { recursive: true, encoding: 'utf-8' })
      .filter((f) => f.endsWith('.tsx'))
      .map((f) => ({ f, src: readFileSync(path.join(dir, f), 'utf-8') }))
      .filter(({ src }) => lists.test(src));
    expect(users.map(({ f }) => f).sort()).toEqual(['CommandPalette.tsx', 'GeoReconPanel.tsx', 'PipelinePanel.tsx', 'RegistrationComparePanel.tsx']);
    for (const { f, src } of users) expect(src, f).toMatch(/useLostItemsStore\(\(s\) => s\.ids\)/);
  });
});

describe('F-04: the crash notice', () => {
  it('offers to reopen the file whether or not the items are marked as lost yet', () => {
    add(1, 'a');
    const early = engineRestartedNote();
    expect(early).toMatchObject({ message: expect.stringContaining('Open the files again'), action: { label: 'Reopen File' } });
    markNativeEntitiesStale();
    const late = engineRestartedNote();
    expect([late.message, late.action?.label]).toEqual([early.message, early.action?.label]);
  });
});
