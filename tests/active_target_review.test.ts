import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { resolveActiveCloudTarget } from '@ui/stores/activeTarget';
import {
  analyzeCloudDnaAction,
  computeGeomFeaturesSelectedAction,
  estimateNormalsSelectedAction,
  evalSfCalcSelectedAction,
  extractComponentsSelectedAction,
  filterOutliersSelectedAction,
  regionGrowSelectedAction,
  subsampleSelectedAction,
} from '@ui/actions/workspaceActions';
import { runCsfAction } from '@ui/actions/reconActions';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };

function makeOctreeMeta(octreeId: number): OctreeMeta {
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
    scalarMin: 0,
    scalarMax: 1,
    hasRgb: false,
    hasIntensity: false,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

function makeCloud(id: number, name = `cloud_${id}`): CloudSummary {
  return {
    id,
    name,
    pointCount: 1000,
    version: 1,
    hasLabels: false,
    scalarFieldNames: [],
    globalShift: [0, 0, 0],
    localBounds: bounds,
  } as unknown as CloudSummary;
}

describe('10.6 review #2: shared active cloud target & hidden-cloud guard', () => {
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

  it('resolveActiveCloudTarget: handles none (no silent fallback), hidden, parent-hidden, multi, and verifying .cnori', () => {
    const s = useSceneStore.getState();
    const c1 = s.addPointCloudEntity({
      name: 'CloudA',
      cloudId: 1,
      octreeMeta: makeOctreeMeta(10),
      cloudSummary: makeCloud(1, 'CloudA'),
      recordUndo: false,
    });
    const c2 = s.addPointCloudEntity({
      name: 'CloudB',
      cloudId: 2,
      octreeMeta: makeOctreeMeta(11),
      cloudSummary: makeCloud(2, 'CloudB'),
      recordUndo: false,
    });
    const verifyingId = s.addPointCloudEntity({
      name: 'StreamingCnori',
      cloudId: null,
      octreeMeta: makeOctreeMeta(12),
      cloudSummary: null,
      recordUndo: false,
    });
    const groupId = s.createGroup('Group1', [c2]);

    // 1. Nothing selected -> none (MUST NOT fall back to visible CloudA)
    const none = resolveActiveCloudTarget(useSceneStore.getState().entities, []);
    expect(none.status).toBe('none');
    expect(none.canRun).toBe(false);
    expect(none.entity).toBeNull();

    // 2. Visible selected cloud -> ready
    const ready = resolveActiveCloudTarget(useSceneStore.getState().entities, [c1]);
    expect(ready.status).toBe('ready');
    expect(ready.canRun).toBe(true);
    expect(ready.entity?.id).toBe(c1);

    // 3. Hidden selected cloud -> hidden (cannot run)
    useSceneStore.getState().toggleVisibility(c1);
    const hidden = resolveActiveCloudTarget(useSceneStore.getState().entities, [c1]);
    expect(hidden.status).toBe('hidden');
    expect(hidden.canRun).toBe(false);
    expect(hidden.entity?.id).toBe(c1);

    // 4. Child inside a hidden parent group -> hidden
    useSceneStore.getState().toggleVisibility(groupId);
    const parentHidden = resolveActiveCloudTarget(useSceneStore.getState().entities, [c2]);
    expect(parentHidden.status).toBe('hidden');
    expect(parentHidden.canRun).toBe(false);
    expect(parentHidden.entity?.id).toBe(c2);
    // Restore group visibility
    useSceneStore.getState().toggleVisibility(groupId);

    // 5. Multi-selection skips non-cloud group and targets first selected pointcloud
    const multi = resolveActiveCloudTarget(useSceneStore.getState().entities, [groupId, c2]);
    expect(multi.status).toBe('ready');
    expect(multi.canRun).toBe(true);
    expect(multi.entity?.id).toBe(c2);

    // 6. Verifying / view-only .cnori (cloudId === null, octreeMeta !== null)
    const verifying = resolveActiveCloudTarget(useSceneStore.getState().entities, [verifyingId]);
    expect(verifying.status).toBe('verifying');
    expect(verifying.canRun).toBe(false);
    expect(verifying.entity?.id).toBe(verifyingId);

    // Same .cnori is allowed when allowOctreeOnly: true (e.g. octree-level subsampling)
    const octAllowed = resolveActiveCloudTarget(useSceneStore.getState().entities, [verifyingId], {
      allowOctreeOnly: true,
    });
    expect(octAllowed.status).toBe('ready');
    expect(octAllowed.canRun).toBe(true);
  });

  it('processing & recon actions do not start a job when selection is empty or target is hidden', async () => {
    const s = useSceneStore.getState();
    const c1 = s.addPointCloudEntity({
      name: 'CloudA',
      cloudId: 1,
      octreeMeta: makeOctreeMeta(10),
      cloudSummary: makeCloud(1, 'CloudA'),
      recordUndo: false,
    });

    // Case A: nothing selected, even though CloudA is visible -> MUST NOT fall back!
    useSceneStore.setState({ selectedIds: [] });
    await subsampleSelectedAction({ mode: 'spatial', minDistance: 0.1 });
    await filterOutliersSelectedAction({ method: 'sor', k: 8, nSigma: 2.0 });
    await analyzeCloudDnaAction();
    await estimateNormalsSelectedAction({ model: 'plane', radius: 0.25 });
    await computeGeomFeaturesSelectedAction(0.25, 1);
    await extractComponentsSelectedAction({ voxelSize: 0.2, minPoints: 10 });
    await regionGrowSelectedAction({ searchRadius: 0.2, maxPlaneDist: 0.05, normalAngleDeg: 15, minPoints: 10 });
    await evalSfCalcSelectedAction('Z * 2', 'Z2');

    expect(useJobStore.getState().jobs).toHaveLength(0);
    expect(engineCalls).toHaveLength(0);

    // Case B: CloudA selected, but hidden -> MUST NOT run any job!
    useSceneStore.getState().selectEntity(c1);
    useSceneStore.getState().toggleVisibility(c1);

    await subsampleSelectedAction({ mode: 'spatial', minDistance: 0.1 });
    await filterOutliersSelectedAction({ method: 'sor', k: 8, nSigma: 2.0 });
    await analyzeCloudDnaAction();
    await estimateNormalsSelectedAction({ model: 'plane', radius: 0.25 });
    await computeGeomFeaturesSelectedAction(0.25, 1);
    await extractComponentsSelectedAction({ voxelSize: 0.2, minPoints: 10 });
    await regionGrowSelectedAction({ searchRadius: 0.2, maxPlaneDist: 0.05, normalAngleDeg: 15, minPoints: 10 });
    await evalSfCalcSelectedAction('Z * 2', 'Z2');
    await runCsfAction(c1, { preset: 'relief' });

    expect(useJobStore.getState().jobs).toHaveLength(0);
    expect(engineCalls).toHaveLength(0);
  });
});
