/**
 * H-06: the registry under concurrent load through N-API — tile fetches running on worker threads
 * (from an in-memory octree and a reopened `.cnori` v2 octree) while octrees and clouds are removed, transforms
 * commit new cloud versions, the scene is listed and an algorithm job reads the cloud.
 *
 * Every tile must be byte-identical to a reference fetch; a fetch issued before its octree is
 * removed must still complete (the worker holds the octree and the cloud columns it reads alive); a fetch issued
 * afterwards must reject cleanly; concurrent transforms (which rebase onto a newer head) must
 * never lose an update.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import type { CloudSummary, OctreeMeta } from '../src/shared/ipc';

let native: NativeAddonModule;
let dir: string;
let cloud: CloudSummary;
let meta: OctreeMeta;
let reopened: OctreeMeta;
let reopenedCloud: CloudSummary;
const reference = new Map<number, string>();

const sha = (b: Uint8Array) => crypto.createHash('sha1').update(b).digest('hex');
const SHIFT_X1 = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Fetches `ids` and checks every tile against the reference. Returns the number of tiles. */
async function fetchAndCheck(octreeId: number, ids: number[]): Promise<number> {
  const batch = await native.fetchOctreeTilesBatch(octreeId, Uint32Array.from(ids));
  for (let i = 0; i < ids.length; ++i) {
    const bytes = batch.pointCounts[i] * 16;
    const tile = batch.payload.subarray(batch.byteOffsets[i], batch.byteOffsets[i] + bytes);
    expect(sha(tile) + sha(new Uint8Array(batch.quant.buffer, batch.quant.byteOffset + i * 24, 24))).toBe(reference.get(ids[i]));
  }
  return ids.length;
}

describe('H-06: registry stress through N-API (tile fetch + commits + removal)', () => {
  beforeAll(async () => {
    native = loadNativeAddon();
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-h06-'));
    cloud = (await native.generateSyntheticCloudAsync({ pointCount: 400_000, seed: 21, includeRgb: true }).promise).cloud;
    meta = (await native.buildOctreeAsync(cloud.id, { maxNodePoints: 16_384, internalLodPoints: 8_192 }).promise).meta;
    expect(meta.nodeCount).toBeGreaterThan(8);
    const all = meta.nodes.map((n) => n.id);
    const batch = await native.fetchOctreeTilesBatch(meta.octreeId, Uint32Array.from(all));
    all.forEach((id, i) => {
      const tile = batch.payload.subarray(batch.byteOffsets[i], batch.byteOffsets[i] + batch.pointCounts[i] * 16);
      reference.set(id, sha(tile) + sha(new Uint8Array(batch.quant.buffer, batch.quant.byteOffset + i * 24, 24)));
    });
    const cnoriPath = path.join(dir, 'stress.cnori');
    await native.saveCnoriCacheAsync(meta.octreeId, cnoriPath, cloud.id);
    const opened = await native.openCnoriCacheAsync(cnoriPath);
    reopened = opened.meta;
    // H-27: a v2 file reopens as a cloud plus an in-memory octree over it (the mmap-backed v1
    // removal case is covered in C++: test_cnori_v2_h27.cpp).
    expect(opened.formatVersion).toBe(2);
    expect(reopened.isMmapBacked).toBe(false);
    expect(reopened.nodeCount).toBe(meta.nodeCount);
    reopenedCloud = opened.cloud!;
    expect(reopenedCloud.pointCount).toBe(400_000);
  });

  afterAll(() => {
    native.removeOctree(meta.octreeId);
    native.removeCloud(cloud.id);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('tiles stay byte-identical while octrees are removed and the cloud is committed concurrently', async () => {
    const ids = meta.nodes.map((n) => n.id);
    const pick = (k: number) => Array.from({ length: k }, (_, i) => ids[(i * 7 + Math.floor(Math.random() * ids.length)) % ids.length]);
    const jobsBefore = native.getJobStats();
    const deadline = Date.now() + 1500;
    let tiles = 0;
    let lists = 0;

    // Fetches from the reopened octree issued before it and its cloud are removed must all
    // complete correctly.
    const inFlight = Array.from({ length: 16 }, () => fetchAndCheck(reopened.octreeId, pick(12)));
    expect(native.removeOctree(reopened.octreeId)).toBe(true);
    expect(native.removeCloud(reopenedCloud.id)).toBe(true);
    tiles += (await Promise.all(inFlight)).reduce((a, b) => a + b, 0);
    // ...and a fetch issued afterwards is refused, not served from freed memory.
    await expect(native.fetchOctreeTilesBatch(reopened.octreeId, Uint32Array.from([ids[0]]))).rejects.toThrow(/not found/i);

    const fetchLoop = async () => {
      while (Date.now() < deadline) tiles += await fetchAndCheck(meta.octreeId, pick(8));
    };
    let committed = 0;
    let conflicts = 0;
    const transformLoop = async () => {
      while (Date.now() < deadline) {
        try {
          await native.applyTransformToCloud(cloud.id, SHIFT_X1);
          committed++;
        } catch (e) {
          // Transforms rebase onto a newer head (up to 16 times); only then may one be refused.
          expect(String((e as Error).message)).toMatch(/changed|conflict/i);
          conflicts++;
        }
      }
    };
    const listLoop = async () => {
      while (Date.now() < deadline) {
        const s = native.listClouds().find((c) => c.id === cloud.id);
        expect(s?.pointCount).toBe(400_000);
        lists++;
        await new Promise((r) => setImmediate(r));
      }
    };
    const jobLoop = async () => {
      while (Date.now() < deadline) {
        const dna = await native.computeCloudDnaAsync(cloud.id);
        expect(dna.pointCount).toBe(400_000);
      }
    };

    await Promise.all([fetchLoop(), fetchLoop(), fetchLoop(), transformLoop(), transformLoop(), listLoop(), jobLoop()]);

    expect(tiles).toBeGreaterThan(100);
    expect(lists).toBeGreaterThan(0);
    expect(committed).toBeGreaterThan(0);
    // No lost update: the version counts every successful commit exactly once.
    const head = native.listClouds().find((c) => c.id === cloud.id)!;
    expect(head.version).toBe(cloud.version + committed);
    expect(head.localBounds.minX).toBeCloseTo(cloud.localBounds.minX + committed, 2);
    expect(native.getJobStats()).toEqual(jobsBefore);
    console.log(`H06 tiles=${tiles} lists=${lists} committed=${committed} conflicts=${conflicts}`);
  });
});
