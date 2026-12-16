/**
 * H-01..H-04 integration tests: drives the native host's RPC core (src/native-host/rpc.ts — the
 * exact code the utilityProcess runs) against the real cnori_native.node, without Electron.
 */
import { describe, it, expect, beforeAll, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { createEngineServer, type EngineServer, type ReplySink } from '../src/native-host/rpc';
import {
  CANCELLED_ERROR_PREFIX,
  isCancelledError,
  type EngineMethod,
  type EngineReply,
  type JobEvent,
} from '../src/shared/engineProtocol';

interface CallOutcome {
  ok: boolean;
  value?: unknown;
  error?: string;
  events: JobEvent[];
}

class TestSink implements ReplySink {
  readonly replies: EngineReply[] = [];
  postMessage(msg: EngineReply): void {
    this.replies.push(msg);
  }
  eventsFor(rpcId: number): JobEvent[] {
    return this.replies.flatMap((r) => (r.kind === 'job' && r.rpcId === rpcId ? [r.event] : []));
  }
  resultFor(rpcId: number) {
    return this.replies.find((r) => r.kind === 'result' && r.rpcId === rpcId) as
      | Extract<EngineReply, { kind: 'result' }>
      | undefined;
  }
}

let nextRpc = 1;

async function call(
  server: EngineServer,
  sink: TestSink,
  method: EngineMethod,
  args: unknown[],
  uiJobId?: string
): Promise<CallOutcome> {
  const rpcId = nextRpc++;
  await server.handle(sink, { kind: 'call', rpcId, method, args, uiJobId });
  const res = sink.resultFor(rpcId);
  if (!res) throw new Error(`no result for rpc ${rpcId}`);
  return res.ok
    ? { ok: true, value: res.value, events: sink.eventsFor(rpcId) }
    : { ok: false, error: res.error, events: sink.eventsFor(rpcId) };
}

describe('Native host RPC (ADR-0001, H-01..H-04)', () => {
  let native: NativeAddonModule;
  let server: EngineServer;
  let sink: TestSink;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-host-'));

  beforeAll(() => {
    native = loadNativeAddon();
    server = createEngineServer(native);
    sink = new TestSink();
  });

  it('rejects file paths that main did not grant, honours read/write modes (ADR-0001 §4a)', async () => {
    const syn = await call(server, sink, 'generateSyntheticCloud', [{ pointCount: 5_000, seed: 3 }]);
    expect(syn.ok).toBe(true);
    const cloudId = (syn.value as { cloud: { id: number } }).cloud.id;
    const target = path.join(tmpDir, 'granted.ply');

    const denied = await call(server, sink, 'saveCloudFile', [cloudId, target, true]);
    expect(denied.ok).toBe(false);
    expect(denied.error).toMatch(/Access denied/);
    expect(fs.existsSync(target)).toBe(false);

    server.grant(target, 'write');
    const saved = await call(server, sink, 'saveCloudFile', [cloudId, target, true]);
    expect(saved.ok).toBe(true);
    expect(fs.existsSync(target)).toBe(true);

    // A write grant does not imply read.
    const readDenied = await call(server, sink, 'loadCloud', [target, { autoGlobalShift: true }]);
    expect(readDenied.ok).toBe(false);
    expect(readDenied.error).toMatch(/Access denied/);
    // H-31: the header probe reads the file too, so it needs the same read grant.
    const probeDenied = await call(server, sink, 'probePly', [target]);
    expect(probeDenied.ok).toBe(false);
    expect(probeDenied.error).toMatch(/Access denied/);

    // Grants are path-normalized (case-insensitive on Windows, relative segments resolved).
    const alias = path.join(tmpDir, '.', process.platform === 'win32' ? 'GRANTED.PLY' : 'granted.ply');
    server.grant(alias, 'read');
    const loaded = await call(server, sink, 'loadCloud', [target, { autoGlobalShift: true }]);
    expect(loaded.ok).toBe(true);
    expect((loaded.value as { clouds: Array<{ pointCount: number }> }).clouds[0].pointCount).toBe(5_000);
    const probed = await call(server, sink, 'probePly', [target]);
    expect(probed.value).toEqual({ format: 'binary_little_endian', vertexCount: 5_000, faceCount: 0 });

    expect((await call(server, sink, 'loadMesh', [123 as unknown as string])).error).toMatch(/expected a file path/);
  });

  it('reports real native progress and cancellability for bound jobs (H-03)', async () => {
    const syn = await call(server, sink, 'generateSyntheticCloud', [{ pointCount: 400_000, seed: 9 }], 'ui-progress-1');
    expect(syn.ok).toBe(true);
    expect(syn.events[0]).toEqual({ type: 'started', cancellable: true });

    const cloudId = (syn.value as { cloud: { id: number } }).cloud.id;
    const oct = await call(server, sink, 'buildOctree', [cloudId, {}], 'ui-progress-2');
    expect(oct.ok).toBe(true);
    const progress = oct.events.filter((e): e is Extract<JobEvent, { type: 'progress' }> => e.type === 'progress');
    expect(progress.length).toBeGreaterThan(0);
    for (const p of progress) {
      expect(p.progress).toBeGreaterThanOrEqual(0);
      expect(p.progress).toBeLessThanOrEqual(1);
      expect(typeof p.stage).toBe('string');
    }

    // Writers are jobs since H-03b part (b): cancellable, with native progress.
    const target = path.join(tmpDir, 'job.xyz');
    server.grant(target, 'write');
    const save = await call(server, sink, 'saveCloudFile', [cloudId, target, false], 'ui-save');
    expect(save.ok).toBe(true);
    expect(save.events[0]).toEqual({ type: 'started', cancellable: true });

    // A call that does not take the job binding is reported as such instead of faking a cancel.
    const clone = await call(server, sink, 'cloneCloud', [cloudId, 'copy'], 'ui-clone');
    expect(clone.ok).toBe(true);
    expect(clone.events[0]).toEqual({ type: 'started', cancellable: false });
  });

  it('cancels a running native job mid-flight and frees its token (H-02)', async () => {
    const rpcId = nextRpc++;
    const t0 = performance.now();
    const running = server.handle(sink, {
      kind: 'call',
      rpcId,
      method: 'generateSyntheticCloud',
      args: [{ pointCount: 50_000_000, seed: 1, includeRgb: true, includeIntensity: true, includeNormals: true }],
      uiJobId: 'ui-cancel',
    });
    // Cancel arrives on the same port while the worker is busy.
    await new Promise((r) => setTimeout(r, 30));
    const cancelRpc = nextRpc++;
    await server.handle(sink, { kind: 'cancel', rpcId: cancelRpc, uiJobId: 'ui-cancel' });
    expect(sink.resultFor(cancelRpc)).toMatchObject({ ok: true, value: true });

    await running;
    const elapsed = performance.now() - t0;
    const res = sink.resultFor(rpcId)!;
    expect(res.ok).toBe(false);
    expect(isCancelledError((res as { error: string }).error)).toBe(true);
    expect((res as { error: string }).error.startsWith(CANCELLED_ERROR_PREFIX)).toBe(true);
    // 50M points with normals would take seconds; cancellation must stop it well before that.
    expect(elapsed).toBeLessThan(5_000);

    // Follow-up calls of a cancelled UI job fail fast without starting native work.
    const follow = await call(server, sink, 'listClouds', [], 'ui-cancel');
    expect(follow.ok).toBe(false);
    expect(isCancelledError(follow.error)).toBe(true);
  });

  it('cancelling an unknown or finished job is a harmless no-op', async () => {
    const rpcId = nextRpc++;
    await server.handle(sink, { kind: 'cancel', rpcId, uiJobId: 'never-started' });
    expect(sink.resultFor(rpcId)).toMatchObject({ ok: true, value: false });
  });

  it('keeps the host JS thread free while formerly-synchronous heavy calls run (H-04)', async () => {
    const syn = await call(server, sink, 'generateSyntheticCloud', [{ pointCount: 2_000_000, seed: 5, includeIntensity: true }]);
    const cloudId = (syn.value as { cloud: { id: number } }).cloud.id;

    for (const [method, args] of [
      ['computeScalarHistogram', [cloudId, 'Intensity', 256]],
      ['getCloudPreview', [cloudId, 2_000_000]],
      ['cloneCloud', [cloudId, 'clone']],
    ] as Array<[EngineMethod, unknown[]]>) {
      const rpcId = nextRpc++;
      let settled = false;
      const p = server.handle(sink, { kind: 'call', rpcId, method, args }).then(() => {
        settled = true;
      });
      // If the native call blocked the JS thread, this immediate could only run after it finished.
      await new Promise((r) => setImmediate(r));
      expect(settled, `${method} must run on a worker thread`).toBe(false);
      await p;
      expect(sink.resultFor(rpcId)?.ok, method).toBe(true);
    }
  });

  it('formerly-synchronous calls reject (not throw) on bad ids, and leak no job bookkeeping', async () => {
    for (const [method, args] of [
      ['fetchOctreeTilesBatch', [999_999, [0]]],
      ['computeScalarHistogram', [999_999]],
      ['cloneCloud', [999_999]],
      ['applyTransformToCloud', [999_999, new Array(16).fill(0)]],
      ['getMeshBuffers', [999_999]],
      ['pickPointOctree', [999_999, null, { rayOrigin: [0, 0, 0], rayDir: [0, 0, -1] }]],
    ] as Array<[EngineMethod, unknown[]]>) {
      const r = await call(server, sink, method, args, `ui-bad-${method}`);
      expect(r.ok, method).toBe(false);
      expect(r.error, method).toMatch(/not found/i);
    }
    // Every beginJob() binding was either consumed and ended, or released by endPendingJob().
    await new Promise((r) => setTimeout(r, 20));
    expect(native.getJobStats()).toEqual({ tokens: 0, progressSinks: 0 });
    expect(server.stats().liveUiJobs).toBe(0);
  });

  it('rejects forged method names instead of reaching Object.prototype', async () => {
    for (const m of ['toString', 'constructor', '__proto__', 'hasOwnProperty']) {
      const r = await call(server, sink, m as EngineMethod, []);
      expect(r.ok, m).toBe(false);
      expect(r.error, m).toMatch(/Unknown engine method/);
    }
  });

  it('runs the SIMD probe and test spiral off the host JS thread (H-04 gap)', async () => {
    for (const [method, args] of [
      ['runSimdMinMaxProbe', [6_000_000]],
      ['getTestSpiral', [1_000_000]],
    ] as Array<[EngineMethod, unknown[]]>) {
      const rpcId = nextRpc++;
      let settled = false;
      const p = server.handle(sink, { kind: 'call', rpcId, method, args }).then(() => (settled = true));
      await new Promise((r) => setImmediate(r));
      expect(settled, method).toBe(false);
      await p;
      expect(sink.resultFor(rpcId)?.ok, method).toBe(true);
    }
    const probe = await call(server, sink, 'runSimdMinMaxProbe', [60_000]);
    expect(probe.value).toMatchObject({ valid: true, count: 60_000 });
    const spiral = await call(server, sink, 'getTestSpiral', [1000]);
    expect((spiral.value as Float32Array).length).toBe(6000);
  });

  it('rejects tile batches whose payload would overflow uint32 offsets, and non-Uint32 typed arrays', async () => {
    const syn = await call(server, sink, 'generateSyntheticCloud', [{ pointCount: 1_000_000, seed: 2 }]);
    const cloudId = (syn.value as { cloud: { id: number } }).cloud.id;
    const oct = await call(server, sink, 'buildOctree', [cloudId, {}]);
    const meta = (oct.value as { meta: { octreeId: number; nodes: Array<{ id: number; pointCount: number }> } }).meta;
    const biggest = meta.nodes.reduce((a, b) => (b.pointCount > a.pointCount ? b : a));
    const repeats = Math.ceil((1.1 * 2 ** 30) / (biggest.pointCount * 16));
    const t0 = performance.now();
    const huge = await call(server, sink, 'fetchOctreeTilesBatch', [meta.octreeId, new Array(repeats).fill(biggest.id)]);
    expect(huge.ok).toBe(false);
    expect(huge.error).toMatch(/exceeds 1 GiB/);
    expect(performance.now() - t0).toBeLessThan(2_000); // rejected before allocating anything

    // The RPC layer normalizes ids with Uint32Array.from; direct addon callers get a type check.
    await expect(
      native.fetchOctreeTilesBatch(meta.octreeId, new Float32Array([0]) as unknown as Uint32Array)
    ).rejects.toThrow(/Uint32Array/);
    const okBatch = await call(server, sink, 'fetchOctreeTilesBatch', [meta.octreeId, new Uint32Array([biggest.id])]);
    expect(okBatch.ok).toBe(true);
  });
});

describe('Native host RPC bookkeeping (fake addon)', () => {
  function fakeNative() {
    let progressCb: ((p: number, s: string) => void) | null = null;
    let resolveList: ((v: unknown) => void) | null = null;
    const native = {
      beginJob: (cb: (p: number, s: string) => void) => {
        progressCb = cb;
        return 77;
      },
      endPendingJob: () => false,
      cancelJob: () => true,
      listClouds: () => new Promise((r) => (resolveList = r)),
    };
    return {
      native: native as unknown as NativeAddonModule,
      emitProgress: (p: number) => progressCb?.(p, 'stage'),
      finish: () => resolveList?.([]),
    };
  }

  it('drops native progress that is dispatched after the result was posted', async () => {
    const f = fakeNative();
    const srv = createEngineServer(f.native);
    const out = new TestSink();
    const done = srv.handle(out, { kind: 'call', rpcId: 1, method: 'listClouds', args: [], uiJobId: 'j' });
    f.emitProgress(0.4);
    f.finish();
    await done;
    f.emitProgress(0.9); // queued TSFN callback delivered late
    const kinds = out.replies.map((r) => (r.kind === 'job' ? r.event.type : r.kind));
    expect(kinds).toEqual(['started', 'progress', 'result']);
  });

  it('expires cancel markers even when the cancel arrives while nothing is running', async () => {
    vi.useFakeTimers();
    try {
      const srv = createEngineServer(fakeNative().native);
      const out = new TestSink();
      await srv.handle(out, { kind: 'cancel', rpcId: 1, uiJobId: 'orphan' });
      expect(srv.stats().cancelledUiJobs).toBe(1);
      vi.advanceTimersByTime(31_000);
      expect(srv.stats().cancelledUiJobs).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });
});
