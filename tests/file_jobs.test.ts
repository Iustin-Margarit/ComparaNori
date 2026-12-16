/**
 * H-03b part (b) + H-35: the 11 file / mesh exports are job-capable, cancellable mid-flight and
 * never damage an existing file; every exporter round-trips through a folder with non-ASCII
 * characters (N-API paths are UTF-8; MSVC narrow paths would use the ANSI code page).
 *
 * Mid-flight cancels use the `beginJob(onProgress, { cancelAtProgress })` test hook: the job's own
 * token is cancelled on the worker thread at the first progress report at or above the threshold.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { CANCELLED_ERROR_PREFIX } from '../src/shared/engineProtocol';
import type { CloudSummary } from '../src/shared/ipc';

const NON_ASCII = 'Măsurători ș ț é 日本';

let native: NativeAddonModule;
let dir: string;
let cloud: CloudSummary;
let octreeId: number;
let meshId: number;
let meshTriangles: number;
let rasterId: number;

const tick = () => new Promise((r) => setTimeout(r, 25));
const file = (name: string) => path.join(dir, name);
const leftovers = () => fs.readdirSync(dir).filter((n) => n.includes('.cnori-tmp'));

function registrySnapshot(): string {
  return JSON.stringify(
    native
      .listClouds()
      .map((c) => [c.id, c.version])
      .sort((a, b) => a[0] - b[0])
  );
}

/**
 * Runs `start` as a bound job that cancels itself at `cancelAt` and checks the contract: binding
 * consumed, `[cancelled]` rejection, progress reached the threshold, no cloud added or committed,
 * no leaked job state, `target` (if given) byte-identical, no staged temporary left.
 */
async function expectCancelled(cancelAt: number, start: () => Promise<unknown>, target?: string): Promise<void> {
  const sentinel = Buffer.from('previous file contents');
  if (target) fs.writeFileSync(target, sentinel);
  const before = registrySnapshot();
  const jobsBefore = native.getJobStats();
  const progress: number[] = [];
  native.beginJob((p) => progress.push(p), { cancelAtProgress: cancelAt });
  let pending: Promise<unknown>;
  try {
    pending = start();
  } finally {
    expect(native.endPendingJob()).toBe(false);
  }
  const outcome = await pending.then(
    () => ({ ok: true as const, msg: '' }),
    (e: unknown) => ({ ok: false as const, msg: String((e as Error)?.message ?? e) })
  );
  expect(outcome.ok).toBe(false);
  expect(outcome.msg.startsWith(CANCELLED_ERROR_PREFIX)).toBe(true);
  await tick();
  expect(progress.length).toBeGreaterThan(0);
  expect(Math.max(...progress)).toBeGreaterThanOrEqual(cancelAt);
  expect(registrySnapshot()).toBe(before);
  expect(native.getJobStats()).toEqual(jobsBefore);
  if (target) expect(fs.readFileSync(target).equals(sentinel)).toBe(true);
  expect(leftovers()).toEqual([]);
}

// Heavy native I/O (11 s for the mesh case alone): a 15 s default timeout fails under a loaded full run, and
// a timed-out case leaves its job running into the next case's job-stat check.
describe('H-03b (b) + H-35: file and mesh jobs', { timeout: 60_000 }, () => {
  beforeAll(async () => {
    native = loadNativeAddon();
    dir = fs.mkdtempSync(path.join(os.tmpdir(), `cnori-${NON_ASCII}-`));
    cloud = (await native.generateSyntheticCloudAsync({ pointCount: 300_000, seed: 5, includeRgb: true, includeIntensity: true }).promise).cloud;
    octreeId = (await native.buildOctreeAsync(cloud.id, {}).promise).meta.octreeId;
    // createDemoMesh caps subdivisions at 5 (~30k items, below one 65,536-item poll window), so the
    // mesh jobs use a 2.5D Delaunay of the 300k cloud (~600k triangles) to cancel mid-write.
    const del = await native.reconstructDelaunayAsync(cloud.id, { useBestFitPlane: false });
    meshId = del.mesh.id;
    meshTriangles = del.mesh.triangleCount;
    expect(meshTriangles).toBeGreaterThan(200_000);
    const rast = await native.rasterizeCloudAsync(cloud.id, { gridStep: 0.25, generateHillshade: true });
    rasterId = rast.rasterId;
    if (rast.rasterCloud) native.removeCloud(rast.rasterCloud.id);
  });

  afterAll(() => {
    native.removeOctree(octreeId);
    native.removeMesh(meshId);
    native.removeCloud(cloud.id);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('every point cloud format saves into and loads from a non-ASCII folder', async () => {
    for (const ext of ['.ply', '.xyz', '.ptx', '.las', '.laz', '.e57', '.pcd']) {
      const p = file(`${NON_ASCII}${ext}`);
      await native.saveCloudAsync(cloud.id, p);
      expect(fs.existsSync(p)).toBe(true);
      const loaded = await native.loadCloudAsync(p).promise;
      expect(loaded.clouds[0].pointCount).toBe(300_000);
      if (ext !== '.e57') expect(loaded.clouds[0].name).toBe(NON_ASCII); // E57 stores its scan name
      for (const c of loaded.clouds) native.removeCloud(c.id);
    }
    expect(leftovers()).toEqual([]);
  });

  it('save cloud (PLY, LAZ, E57) and multi-scan E57: cancel mid-write keeps the old file', async () => {
    await expectCancelled(0.3, () => native.saveCloudAsync(cloud.id, file('a.ply')), file('a.ply'));
    await expectCancelled(0.3, () => native.saveCloudAsync(cloud.id, file('a.laz')), file('a.laz'));
    await expectCancelled(0.3, () => native.saveCloudAsync(cloud.id, file('a.e57')), file('a.e57'));
    await expectCancelled(0.3, () => native.saveE57MultiAsync([cloud.id, cloud.id], file('m.e57')), file('m.e57'));
    const multi = file(`${NON_ASCII} multi.e57`);
    await native.saveE57MultiAsync([cloud.id, cloud.id], multi);
    const loaded = await native.loadCloudAsync(multi).promise;
    expect(loaded.clouds.length).toBe(2);
    for (const c of loaded.clouds) native.removeCloud(c.id);
  });

  it('load cloud: a cancelled load registers nothing', async () => {
    const p = file('load.ply');
    await native.saveCloudAsync(cloud.id, p);
    await expectCancelled(0.3, () => native.loadCloudAsync(p).promise);
  });

  it('.cnori save / open: cancellable, UTF-8 round trip', async () => {
    const p = file(`${NON_ASCII}.cnori`);
    await expectCancelled(0, () => native.saveCnoriCacheAsync(octreeId, p, cloud.id), p);
    fs.rmSync(p);
    await native.saveCnoriCacheAsync(octreeId, p, cloud.id);
    const opened = await native.openCnoriCacheAsync(p);
    expect(opened.meta.totalPoints).toBe(300_000);
    expect(opened.cloud?.pointCount).toBe(300_000);
    // H-27c: the opened cloud's columns map the file (no RAM), and saving the open cloud over the
    // file it maps succeeds (Windows used to refuse to replace a mapped file).
    expect(opened.cloud?.memoryBytes).toBe(0);
    const size = fs.statSync(p).size;
    await native.saveCnoriCacheAsync(opened.meta.octreeId, p, opened.cloud!.id);
    expect(fs.statSync(p).size).toBe(size);
    expect(leftovers()).toEqual([]);
    const tiles = await native.fetchOctreeTilesBatch(opened.meta.octreeId, [0]);
    expect(tiles.pointCounts[0]).toBeGreaterThan(0);
    native.removeOctree(opened.meta.octreeId);
    native.removeCloud(opened.cloud!.id);
    await expectCancelled(0, () => native.openCnoriCacheAsync(p));
  });

  it('mesh save / load / sample: cancellable, UTF-8 round trip for every mesh format', async () => {
    for (const ext of ['.obj', '.stl', '.ply', '.glb']) {
      const p = file(`${NON_ASCII}${ext}`);
      await expectCancelled(0.3, () => native.saveMeshAsync(meshId, p), p);
      await native.saveMeshAsync(meshId, p);
      const loaded = await native.loadMeshAsync(p);
      expect(loaded.mesh.triangleCount).toBe(meshTriangles);
      native.removeMesh(loaded.mesh.id);
      await expectCancelled(0.2, () => native.loadMeshAsync(p));
    }
    await expectCancelled(0.3, () => native.samplePointsOnMeshAsync(meshId, 2_000_000, 1));
    await expect(native.samplePointsOnMeshAsync(meshId, 1e12, 1)).rejects.toThrow(/at most/);
  });

  it('GeoTIFF and contour (DXF / SHP / CSV) exports + vector load: cancellable, UTF-8 round trip', async () => {
    const tif = file(`${NON_ASCII}.tif`);
    await expectCancelled(0, () => native.exportGeoTiffAsync(rasterId, tif, true), tif);
    await native.exportGeoTiffAsync(rasterId, tif, true);
    expect(fs.statSync(tif).size).toBeGreaterThan(100);

    // The synthetic raster is noisy: a 2 m interval already gives ~30k contours (finer intervals
    // grow to hundreds of MB). Progress is [0, 0.5] extraction (per level), [0.5, 1] writing.
    await expectCancelled(0.25, () => native.exportContoursAsync(rasterId, 2, file('x.dxf')), file('x.dxf'));
    for (const ext of ['.dxf', '.shp', '.csv']) {
      const p = file(`${NON_ASCII}${ext}`);
      await expectCancelled(0.75, () => native.exportContoursAsync(rasterId, 2, p), p);
      const out = await native.exportContoursAsync(rasterId, 2, p);
      expect(out.contourCount).toBeGreaterThan(0);
      if (ext !== '.csv') {
        const vec = await native.loadVectorPolylinesAsync(p);
        expect(vec.polylineCount).toBe(out.contourCount);
        await expectCancelled(0, () => native.loadVectorPolylinesAsync(p));
      }
    }
  });

  it('target-label alignment: a cancel after the solve never commits the linked scan', async () => {
    const ref = file('ref-targets.txt');
    const ali = file('ali-targets.txt');
    const pts = [
      [0, 0, 0],
      [10, 0, 1],
      [0, 8, 2],
      [7, 9, 0.5],
    ];
    fs.writeFileSync(ref, 'TargetID,X,Y,Z\n' + pts.map((p, i) => `${i + 1},${p[0]},${p[1]},${p[2]}`).join('\n') + '\n');
    fs.writeFileSync(ali, 'TargetID,X,Y,Z\n' + pts.map((p, i) => `${i + 1},${p[0] - 2},${p[1] + 1},${p[2]}`).join('\n') + '\n');
    const r = (await native.loadCloudAsync(ref).promise).clouds[0];
    const a = (await native.loadCloudAsync(ali).promise).clouds[0];
    const scan = await native.cloneCloud(cloud.id, 'scan');
    await expectCancelled(0.2, () => native.alignByTargetLabelsAsync(r.id, a.id, scan.id));
    const done = await native.alignByTargetLabelsAsync(r.id, a.id, scan.id);
    expect(done.ok).toBe(true);
    expect(done.updatedScan?.version).toBe(scan.version + 1);
    for (const id of [r.id, a.id, scan.id]) native.removeCloud(id);
  });
});
