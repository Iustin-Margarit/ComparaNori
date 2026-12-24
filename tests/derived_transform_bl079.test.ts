/**
 * BL-079: an entity derived from another entity's local points (clip, segmentation, repeat-slice,
 * clone, subsample, filters, components, reconstruction outputs, mesh sampling) takes the
 * source's transform. Before, every output started at identity, so the pieces of a cloud moved
 * with the gizmo (transform not baked) jumped back to where the cloud was before the move.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  cloneSelectedCloudAction,
  executeSegmentationAction,
  extractClipBoxAction,
  extractComponentsSelectedAction,
  registerViewportEngine,
  repeatSliceAction,
  sampleSelectedMeshAction,
  subsampleSelectedAction,
} from '@ui/actions/workspaceActions';
import {
  detectRansacAction,
  extractFacetsAction,
  labelConnectedSurfacesAction,
  rasterizeCloudAction,
  reconstructDelaunayAction,
  runVirtualBroomAction,
} from '@ui/actions/reconActions';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';
import type { ViewportEngine } from '../src/engine/viewportEngine';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };

function meta(octreeId: number): OctreeMeta {
  return {
    octreeId,
    name: `oct${octreeId}`,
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
}

function cloud(id: number): CloudSummary {
  return {
    id,
    name: `cloud${id}`,
    pointCount: 10,
    version: 1,
    hasLabels: false,
    scalarFieldNames: [],
    globalShift: [0, 0, 0],
    localBounds: bounds,
  } as unknown as CloudSummary;
}

function mesh(id: number): MeshSummary {
  return {
    id,
    name: `mesh${id}`,
    vertexCount: 3,
    triangleCount: 1,
    surfaceArea: 1,
    globalShift: [0, 0, 0],
    localBounds: bounds,
    globalBounds: bounds,
  } as unknown as MeshSummary;
}

/** A gizmo move: rotate 90° about Z and translate (12, −3, 4) (row-major). */
const MOVED = [0, -1, 0, 12, 1, 0, 0, -3, 0, 0, 1, 4, 0, 0, 0, 1];

const scene = () => useSceneStore.getState();
let engine: Record<string, (...args: unknown[]) => unknown>;
let srcId = '';
let nextId = 50;

/** Entities created by the action under test (everything but the source and groups). */
const outputs = () =>
  Object.values(scene().entities).filter((e) => e.id !== srcId && (e.kind === 'pointcloud' || e.kind === 'mesh'));

function expectAllMoved(minCount: number): void {
  const outs = outputs();
  expect(outs.length).toBeGreaterThanOrEqual(minCount);
  for (const e of outs) expect(e.transform).toEqual(MOVED);
}

describe('BL-079: derived entities keep the source transform', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.setState({ maxEntries: 100 });
    useJobStore.setState({ jobs: [] });
    nextId = 50;
    const fresh = () => cloud(nextId++);
    engine = {
      bindNextCall: () => {},
      buildOctree: async (id) => ({ meta: meta(1000 + (id as number)), elapsedMs: 1 }),
      clipCloudByBox: async () => ({ clouds: [fresh(), fresh()], elapsedMs: 1 }),
      segmentCloudBrush: async () => ({ clouds: [fresh(), fresh()], selectedCount: 5, totalCount: 10, bitmaskBytes: 2, elapsedMs: 1 }),
      repeatSliceCloud: async () => ({ clouds: [fresh(), fresh(), fresh()], contours: [], elapsedMs: 1 }),
      cloneCloud: async () => fresh(),
      subsampleCloud: async () => ({ cloud: fresh(), elapsedMs: 1 }),
      extractConnectedComponents: async () => ({
        splitClouds: [fresh(), fresh()],
        labeledCloud: null,
        regionCount: 2,
        assignedPoints: 10,
        elapsedMs: 1,
      }),
      detectRansacPrimitives: async () => ({
        ok: true,
        primitives: [{}],
        labeledCloud: fresh(),
        primitiveMeshes: [mesh(nextId++)],
        subsetClouds: [fresh()],
        assignedPoints: 5,
        unassignedPoints: 5,
        elapsedMs: 1,
      }),
      reconstructDelaunay2d5: async () => ({ mesh: mesh(nextId++), trimmedTriangles: 0, elapsedMs: 1 }),
      rasterizeCloud: async () => ({
        rasterId: 1,
        width: 4,
        height: 4,
        gridStep: 0.5,
        minHeight: 0,
        maxHeight: 1,
        contourCount: 0,
        contourLevelsSkipped: 0,
        rasterCloud: fresh(),
        rasterMesh: mesh(nextId++),
        elapsedMs: 1,
      }),
      extractFacets: async () => ({
        facets: [{}],
        labeledCloud: fresh(),
        facetsMesh: mesh(nextId++),
        elapsedMs: 1,
      }),
      runVirtualBroom: async () => ({
        cleanCloud: fresh(),
        removedCloud: fresh(),
        cleanCount: 8,
        removedCount: 2,
        windowsSwept: 3,
        elapsedMs: 1,
      }),
      labelConnectedSurfaces: async () => ({
        surfaces: [{}],
        labeledCloud: fresh(),
        splitClouds: [],
        assignedPoints: 10,
        elapsedMs: 1,
      }),
      samplePointsOnMesh: async () => ({ cloud: fresh(), elapsedMs: 1 }),
    };
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
    srcId = scene().addPointCloudEntity({ name: 'src', cloudId: 1, octreeMeta: meta(2), cloudSummary: cloud(1), recordUndo: false });
    scene().setEntityTransformRaw(srcId, MOVED);
    scene().selectEntity(srcId);
  });

  afterEach(() => {
    registerViewportEngine(null);
    vi.unstubAllGlobals();
    scene().resetStore();
  });

  it('clip-box extraction (inside and outside)', async () => {
    await extractClipBoxAction(true);
    expectAllMoved(2);
  });

  it('sphere-brush segmentation split', async () => {
    registerViewportEngine({} as ViewportEngine);
    useToolStore.setState({ activeTool: 'segment-brush', brushStrokes: [{ center: [0, 0, 0], radius: 1, erase: false }] as never });
    await executeSegmentationAction('split');
    expectAllMoved(2);
  });

  it('repeat-slice cross-sections', async () => {
    await repeatSliceAction();
    expectAllMoved(3);
  });

  it('clone, subsample and split connected components', async () => {
    await cloneSelectedCloudAction();
    scene().selectEntity(srcId);
    await subsampleSelectedAction({ mode: 'random', targetCount: 5 } as never);
    // subsample hides srcId; restore visibility before testing extractComponents on srcId (10.6 review #2).
    if (!scene().entities[srcId].visible) scene().toggleVisibility(srcId);
    scene().selectEntity(srcId);
    await extractComponentsSelectedAction({ voxelSize: 0.25, minPoints: 1, autoColor: true, splitClouds: true });
    expectAllMoved(4);
  });

  it('reconstruction outputs: RANSAC clouds and meshes, Delaunay mesh', async () => {
    await detectRansacAction(srcId, { detectPlanes: true });
    await reconstructDelaunayAction(srcId, {});
    expect(outputs().filter((e) => e.kind === 'mesh')).toHaveLength(2);
    expectAllMoved(4);
  });

  it('BL-125: a raster is made where the scene shows the cloud, so its cloud and mesh are not moved again', async () => {
    const rasterize = vi.fn(engine.rasterizeCloud);
    engine.rasterizeCloud = rasterize;
    const params = { gridStep: 0.5, generateCloud: true, generateMesh: true, contourInterval: 0 } as never;
    await rasterizeCloudAction(srcId, params);
    expect(rasterize).toHaveBeenCalledWith(1, params, MOVED);
    expect(outputs()).toHaveLength(2);
    for (const e of outputs()) expect(e.transform).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  });

  it('GeoRecon outputs: 3D facets cloud+mesh, virtual broom, connected surfaces', async () => {
    await extractFacetsAction(srcId, { maxDistance: 0.05, maxAngleDeg: 20, minPoints: 10, generateMesh: true });
    await runVirtualBroomAction(srcId, { broomWidth: 5, stepLength: 2, aboveThickness: 0.15, belowThickness: 0.15 });
    await labelConnectedSurfacesAction(srcId, {
      maxGap: 0.25,
      maxNormalAngleDeg: 25,
      minPoints: 10,
      autoColor: true,
      splitClouds: false,
    });
    expect(outputs().filter((e) => e.kind === 'mesh')).toHaveLength(1);
    expectAllMoved(5);
  });

  it('points sampled on a moved mesh', async () => {
    const meshEid = scene().addMeshEntity({ name: 'm', meshSummary: mesh(7), recordUndo: false });
    scene().setEntityTransformRaw(meshEid, MOVED);
    scene().removeEntities([srcId]);
    srcId = meshEid;
    await sampleSelectedMeshAction(meshEid, 100);
    expectAllMoved(1);
  });

  it('moving the source afterwards does not move the output', async () => {
    await cloneSelectedCloudAction();
    const [out] = outputs();
    scene().setEntityTransformRaw(srcId, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(scene().entities[out.id].transform).toEqual(MOVED);
  });

  it('a new entity without a source still starts at identity', () => {
    const id = scene().addPointCloudEntity({ name: 'n', cloudId: 9, octreeMeta: meta(10), recordUndo: false });
    expect(scene().entities[id].transform).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  });
});
