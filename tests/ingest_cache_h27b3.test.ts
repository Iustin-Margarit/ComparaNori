/**
 * H-27b3: opening a point file larger than the RAM budget streams it into a mapped `.cnori` in the
 * engine's cache folder (H-27b2 ingest + H-27c mapped open).
 *
 *  - The trigger (`shouldIngest`): a streamable format whose estimated in-RAM size exceeds the budget.
 *  - The engine picks the cache path; the renderer only names the (granted) input file.
 *  - The cache file's name is removed once it is open, so nothing is left in the folder and the
 *    space is freed when the cloud is released; a cancelled or failed ingest leaves nothing either.
 *  - Main's startup sweep deletes only files whose writer process is gone.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { cacheFilePrefix, createEngineServer, type ReplySink } from '../src/native-host/rpc';
import { prepareCacheDir } from '../src/main/cnoriCache';
import { shouldIngest } from '../src/ui/actions/fileRouting';
import { CANCELLED_ERROR_PREFIX, type EngineMethod, type EngineReply } from '../src/shared/engineProtocol';
import type { IngestResult, PointFileProbe } from '../src/shared/ipc';

const probe = (p: Partial<PointFileProbe>): PointFileProbe => ({
  streamable: true,
  scanRecords: [],
  scanRowBytes: [],
  estimatedBytes: 0,
  ramBudgetBytes: 1000,
  ...p,
});

describe('H-27b3: ingest trigger', () => {
  it('ingests only a streamable file whose estimated size exceeds the budget', () => {
    expect(shouldIngest(probe({ estimatedBytes: 1001 }))).toBe(true);
    expect(shouldIngest(probe({ estimatedBytes: 1000 }))).toBe(false);
    expect(shouldIngest(probe({ estimatedBytes: 5000, streamable: false }))).toBe(false);
    expect(shouldIngest(probe({ estimatedBytes: 5000, ramBudgetBytes: 0 }))).toBe(false);
  });
});

describe('H-27b3: startup sweep of the cache folder', () => {
  let root: string;
  beforeAll(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-h27b3-sweep-'));
  });
  afterAll(() => fs.rmSync(root, { recursive: true, force: true }));

  it('creates the folder and deletes only files of dead writers', async () => {
    const dir = path.join(root, 'cnori-cache');
    const names = [
      'ingest-111-1-aa-0.cnori', // dead writer: removed
      '.ingest-111-1-aa-0.111-1.cnori-tmp.cnori.spill', // dead writer's staged spill: removed
      'ingest-222-3-bb-0.cnori', // live writer (another instance): kept
      'notes.txt', // not ours: kept
    ];
    fs.mkdirSync(dir, { recursive: true });
    for (const n of names) fs.writeFileSync(path.join(dir, n), 'x');
    fs.mkdirSync(path.join(dir, 'ingest-111-dir')); // a folder is never touched

    const res = await prepareCacheDir(dir, (pid) => pid === 222);
    expect(res.removed.sort()).toEqual([names[0], names[1]].sort());
    expect(fs.readdirSync(dir).sort()).toEqual(['ingest-111-dir', names[2], names[3]].sort());

    const fresh = path.join(root, 'new', 'cnori-cache');
    expect(await prepareCacheDir(fresh, () => false)).toEqual({ removed: [], kept: [] });
    expect(fs.statSync(fresh).isDirectory()).toBe(true);
  });
});

class Sink implements ReplySink {
  readonly replies: EngineReply[] = [];
  postMessage(msg: EngineReply): void {
    this.replies.push(msg);
  }
}

describe('H-27b3: engine ingest into the cache folder', { timeout: 60_000 }, () => {
  let native: NativeAddonModule;
  let work: string;
  let cacheDir: string;
  let source: string;
  let pointCount: number;
  let nextRpc = 1;
  const sink = new Sink();

  async function call(server: ReturnType<typeof createEngineServer>, method: EngineMethod, args: unknown[], uiJobId?: string) {
    const rpcId = nextRpc++;
    await server.handle(sink, { kind: 'call', rpcId, method, args, uiJobId });
    const res = sink.replies.find((r) => r.kind === 'result' && r.rpcId === rpcId) as Extract<EngineReply, { kind: 'result' }>;
    const events = sink.replies.flatMap((r) => (r.kind === 'job' && r.rpcId === rpcId ? [r.event] : []));
    return { res, events };
  }

  beforeAll(async () => {
    native = loadNativeAddon();
    work = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-h27b3-Măsurători-'));
    cacheDir = path.join(work, 'cnori-cache');
    fs.mkdirSync(cacheDir);
    const syn = await native.generateSyntheticCloudAsync({ pointCount: 200_000, seed: 11, includeRgb: true, includeIntensity: true }).promise;
    pointCount = syn.cloud.pointCount;
    source = path.join(work, 'scan.ply');
    await native.saveCloudAsync(syn.cloud.id, source, { binary: true });
    native.removeCloud(syn.cloud.id);
  });
  afterAll(() => fs.rmSync(work, { recursive: true, force: true }));

  it('probes, ingests, opens mapped and leaves no file in the cache folder', async () => {
    const server = createEngineServer(native, { cacheDir });
    server.grant(source, 'read');

    const p = await call(server, 'probePointFile', [source, {}]);
    expect(p.res.ok).toBe(true);
    const pr = (p.res as { value: PointFileProbe }).value;
    expect(pr.streamable).toBe(true);
    expect(pr.scanRecords).toEqual([pointCount]);
    expect(pr.estimatedBytes).toBe(pointCount * pr.scanRowBytes[0]);
    expect(pr.ramBudgetBytes).toBeGreaterThan(0);

    const before = native.listClouds().length;
    const r = await call(server, 'ingestCloudToCache', [source, {}], 'ui-ingest-1');
    expect(r.res.ok).toBe(true);
    const value = (r.res as { value: IngestResult }).value;
    expect(value.scans).toHaveLength(1);
    const sc = value.scans[0];
    expect(sc.cloud.pointCount).toBe(pointCount);
    expect(sc.meta.totalPoints).toBe(pointCount);
    expect(sc.meta.sourcePath).toBe(source);
    // Gemini F-01: the entity shows the file's name, not the cache file's.
    expect(sc.cloud.name).toBe('scan');
    expect(sc.meta.name).toBe('scan');
    // Gemini F-02: elapsedMs is the ingest, which includes the open's file write; the open is separate.
    expect(sc.ingest.openElapsedMs).toBeGreaterThanOrEqual(0);
    expect(sc.ingest.elapsedMs).toBeGreaterThan(sc.ingest.openElapsedMs);
    expect(sc.cacheUnlinked).toBe(true);
    expect(fs.readdirSync(cacheDir)).toEqual([]);
    expect(native.listClouds().length).toBe(before + 1);
    // Job-bound: cancellable, with native progress from the ingest passes.
    expect(r.events[0]).toEqual({ type: 'started', cancellable: true });
    expect(r.events.some((e) => e.type === 'progress' && e.stage.startsWith('Ingest'))).toBe(true);

    // The cloud is fully usable: a histogram over its mapped columns.
    const hist = await native.computeScalarHistogram(sc.cloud.id, 'Intensity', 16);
    expect(hist.valid).toBe(true);
    expect(hist.totalCount).toBe(pointCount);

    expect(native.removeOctree(sc.meta.octreeId)).toBe(true);
    expect(native.removeCloud(sc.cloud.id)).toBe(true);
    expect(native.listClouds().length).toBe(before);
  });

  it('refuses an input main did not grant, and works only with a cache folder', async () => {
    const server = createEngineServer(native, { cacheDir });
    const denied = await call(server, 'ingestCloudToCache', [source, {}]);
    expect(denied.res.ok).toBe(false);
    expect((denied.res as { error: string }).error).toMatch(/Access denied/);

    const noCache = createEngineServer(native);
    noCache.grant(source, 'read');
    const r = await call(noCache, 'ingestCloudToCache', [source, {}]);
    expect(r.res.ok).toBe(false);
    expect((r.res as { error: string }).error).toMatch(/no cache folder/);
    expect(fs.readdirSync(cacheDir)).toEqual([]);
  });

  it('a cancel mid-ingest rejects as cancelled, adds no cloud and leaves nothing in the folder', async () => {
    const before = JSON.stringify(native.listClouds().map((c) => c.id));
    const jobsBefore = native.getJobStats();
    const base = path.join(cacheDir, `${cacheFilePrefix(process.pid)}cancel`);
    for (const at of [0.1, 0.5, 0.9]) {
      native.beginJob(() => {}, { cancelAtProgress: at });
      let pending: Promise<unknown>;
      try {
        pending = native.ingestCloudToCnoriAsync(source, base, {});
      } finally {
        expect(native.endPendingJob()).toBe(false);
      }
      const msg = await pending.then(
        () => 'resolved',
        (e: unknown) => String((e as Error).message)
      );
      expect(msg.startsWith(CANCELLED_ERROR_PREFIX)).toBe(true);
      expect(fs.readdirSync(cacheDir)).toEqual([]);
      expect(JSON.stringify(native.listClouds().map((c) => c.id))).toBe(before);
    }
    await new Promise((r) => setTimeout(r, 25));
    expect(native.getJobStats()).toEqual(jobsBefore);
  });

  it('a file that fails to ingest leaves nothing behind', async () => {
    const bad = path.join(work, 'bad.las');
    fs.writeFileSync(bad, 'LASF but not really');
    const base = path.join(cacheDir, `${cacheFilePrefix(process.pid)}bad`);
    await expect(native.ingestCloudToCnoriAsync(bad, base, {})).rejects.toThrow();
    expect(fs.readdirSync(cacheDir)).toEqual([]);
  });
});
