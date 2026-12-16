/**
 * BL-076: a `.cnori` v2 open can return its octree before the node data is verified, so the first
 * frame reads the root tiles only. The octree checks each node when it is first fetched (a damaged
 * node arrives empty); `finishCnoriOpen` verifies the rest and is the only way the cloud reaches
 * operators. Removing the octree first drops the pending cloud.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { createEngineServer, type ReplySink } from '../src/native-host/rpc';
import type { EngineMethod, EngineReply } from '../src/shared/engineProtocol';
import type { CloudSummary, CnoriFinishResult, CnoriOpenResult, OctreeMeta } from '../src/shared/ipc';
import { useSceneStore } from '../src/ui/stores/sceneStore';

class Sink implements ReplySink {
  readonly replies: EngineReply[] = [];
  postMessage(msg: EngineReply): void {
    this.replies.push(msg);
  }
}

/** Byte offset of the x value of the last point: inside the last non-empty node's data. */
function lastPointX(bytes: Buffer): number {
  const totalPoints = Number(bytes.readBigUInt64LE(24));
  const dataOffset = Number(bytes.readBigUInt64LE(160));
  return dataOffset + (totalPoints - 1) * 4;
}

describe('BL-076: deferred .cnori verification through the engine', { timeout: 60_000 }, () => {
  let native: NativeAddonModule;
  let work: string;
  let good: string;
  let bad: string;
  let pointCount: number;
  let nextRpc = 1;
  const sink = new Sink();
  let server: ReturnType<typeof createEngineServer>;

  async function call(method: EngineMethod, args: unknown[], uiJobId?: string) {
    const rpcId = nextRpc++;
    await server.handle(sink, { kind: 'call', rpcId, method, args, uiJobId });
    const res = sink.replies.find((r) => r.kind === 'result' && r.rpcId === rpcId) as Extract<EngineReply, { kind: 'result' }>;
    const events = sink.replies.flatMap((r) => (r.kind === 'job' && r.rpcId === rpcId ? [r.event] : []));
    return { res, events };
  }
  const value = <T>(r: { res: Extract<EngineReply, { kind: 'result' }> }): T => {
    expect(r.res.ok).toBe(true);
    return (r.res as { value: T }).value;
  };
  const error = (r: { res: Extract<EngineReply, { kind: 'result' }> }): string => {
    expect(r.res.ok).toBe(false);
    return (r.res as { error: string }).error;
  };

  beforeAll(async () => {
    native = loadNativeAddon();
    work = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-bl076-'));
    const syn = await native.generateSyntheticCloudAsync({ pointCount: 300_000, seed: 76, includeRgb: true, includeIntensity: true })
      .promise;
    pointCount = syn.cloud.pointCount;
    const oct = (await native.buildOctreeAsync(syn.cloud.id, {}).promise).meta.octreeId;
    good = path.join(work, 'good.cnori');
    await native.saveCnoriCacheAsync(oct, good, syn.cloud.id);
    native.removeOctree(oct);
    native.removeCloud(syn.cloud.id);
    const bytes = fs.readFileSync(good);
    bytes[lastPointX(bytes)] ^= 0x10;
    bad = path.join(work, 'bad.cnori');
    fs.writeFileSync(bad, bytes);
    server = createEngineServer(native, {});
    server.grant(good, 'read');
    server.grant(bad, 'read');
  });
  afterAll(() => fs.rmSync(work, { recursive: true, force: true }));

  it('shows the octree first, then hands out the cloud once all of it is verified', async () => {
    const before = native.listClouds().length;
    const open = value<CnoriOpenResult>(await call('openCnoriCache', [good, { deferVerify: true }]));
    expect(open.pendingVerify).toBe(true);
    expect(open.cloud).toBeUndefined();
    expect(open.elapsedMs).toBeGreaterThan(0); // review F-02: the open reports its own time
    expect(native.listClouds().length).toBe(before); // nothing for operators yet
    const root = await native.fetchOctreeTilesBatch(open.meta.octreeId, [0]);
    expect(root.pointCounts[0]).toBeGreaterThan(0);

    const fin = await call('finishCnoriOpen', [open.meta.octreeId], 'ui-verify-1');
    const done = value<CnoriFinishResult>(fin);
    expect(done.cloud.pointCount).toBe(pointCount);
    expect(done.elapsedMs).toBeGreaterThan(0);
    expect(native.listClouds().length).toBe(before + 1);
    expect(fin.events[0]).toEqual({ type: 'started', cancellable: true });
    expect(fin.events.some((e) => e.type === 'progress' && e.stage.startsWith('Verifying'))).toBe(true);
    const hist = await native.computeScalarHistogram(done.cloud.id, 'Intensity', 8);
    expect(hist.totalCount).toBe(pointCount);

    // Only once, and only for a deferred open.
    expect(error(await call('finishCnoriOpen', [open.meta.octreeId]))).toMatch(/No \.cnori open is waiting/);
    const plain = value<CnoriOpenResult>(await call('openCnoriCache', [good]));
    expect(plain.pendingVerify).toBeUndefined();
    expect(plain.cloud?.pointCount).toBe(pointCount);
    expect(error(await call('finishCnoriOpen', [plain.meta.octreeId]))).toMatch(/No \.cnori open is waiting/);

    for (const o of [open, plain]) native.removeOctree(o.meta.octreeId);
    native.removeCloud(done.cloud.id);
    native.removeCloud(plain.cloud!.id);
  });

  it('drops the pending cloud with its octree', async () => {
    const before = native.listClouds().length;
    const open = value<CnoriOpenResult>(await call('openCnoriCache', [good, { deferVerify: true }]));
    expect(native.removeOctree(open.meta.octreeId)).toBe(true);
    expect(error(await call('finishCnoriOpen', [open.meta.octreeId]))).toMatch(/No \.cnori open is waiting/);
    expect(native.listClouds().length).toBe(before);
  });

  it('a damaged node arrives empty and the cloud is refused', async () => {
    // A full open refuses the file outright.
    expect(error(await call('openCnoriCache', [bad]))).toMatch(/checksum mismatch in node/);

    const before = native.listClouds().length;
    const open = value<CnoriOpenResult>(await call('openCnoriCache', [bad, { deferVerify: true }]));
    const all = Uint32Array.from({ length: open.meta.nodeCount }, (_, i) => i);
    const tiles = await native.fetchOctreeTilesBatch(open.meta.octreeId, all);
    const shown = tiles.pointCounts.reduce((a, b) => a + b, 0);
    expect(tiles.pointCounts[0]).toBeGreaterThan(0);
    expect(shown).toBeLessThan(pointCount); // the damaged node's points are not sent
    expect(tiles.payload.byteLength).toBeGreaterThan(0);

    expect(error(await call('finishCnoriOpen', [open.meta.octreeId]))).toMatch(/checksum mismatch in node .*bad\.cnori/);
    expect(native.listClouds().length).toBe(before);
    native.removeOctree(open.meta.octreeId);
  });
});

describe('BL-076: attaching the verified cloud to its entity', () => {
  beforeEach(() => useSceneStore.getState().resetStore());

  const meta = (octreeId: number) => ({ octreeId, localBounds: { valid: true }, globalShift: [0, 0, 0] }) as unknown as OctreeMeta;
  const summary = (id: number) => ({ id, pointCount: 10, scalarFieldNames: [] }) as unknown as CloudSummary;

  it('attaches once, to the entity that shows that octree', () => {
    const s = useSceneStore.getState();
    const eid = s.addPointCloudEntity({ name: 'c', cloudId: null, octreeMeta: meta(5) });
    expect(s.attachVerifiedCloud(eid, 6, summary(9), [])).toBe(false); // another octree
    expect(s.attachVerifiedCloud('ent-none', 5, summary(9), [])).toBe(false);
    expect(s.attachVerifiedCloud(eid, 5, summary(9), [])).toBe(true);
    const e = useSceneStore.getState().entities[eid];
    expect(e.cloudId).toBe(9);
    expect(e.cloudSummary?.id).toBe(9);
    expect(s.attachVerifiedCloud(eid, 5, summary(10), [])).toBe(false); // already has a cloud
    expect(useSceneStore.getState().entities[eid].cloudId).toBe(9);
  });
});
