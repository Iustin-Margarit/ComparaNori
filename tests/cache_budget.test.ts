/**
 * H-09: the native engine's derived-data caches (shared KD-trees, packed octree tiles) live under
 * one RAM budget set from the renderer's adaptive HardwareBudget. Tile fetches fill the cache, a
 * refetch is identical, a lower budget evicts at once, and removing the octree releases its tiles.
 */
import { describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { ENGINE_METHODS, type EngineEvent } from '../src/shared/engineProtocol';
import { keepEngineCacheBudget } from '../src/ui/engineCacheBudget';

const native = loadNativeAddon();
const GiB = 1024 ** 3;

describe('H-09: engine cache budget', () => {
  it('is routed to the native host', () => {
    expect(ENGINE_METHODS).toContain('setCacheBudget');
    expect(ENGINE_METHODS).toContain('getCacheStats');
  });

  it('rejects invalid budgets', () => {
    expect(() => native.setCacheBudget(-1)).toThrow();
    expect(() => native.setCacheBudget(Number.NaN)).toThrow();
  });

  it('caches fetched tiles within the budget and frees them with the octree', async () => {
    native.setCacheBudget(GiB);
    const { cloud } = await native.generateSyntheticCloudAsync({ pointCount: 400_000, seed: 9, includeRgb: true })
      .promise;
    const { meta } = await native.buildOctreeAsync(cloud.id).promise;
    const before = native.getCacheStats();
    const ids = Array.from({ length: meta.nodeCount }, (_, i) => i);

    const a = await native.fetchOctreeTilesBatch(meta.octreeId, ids);
    const filled = native.getCacheStats();
    expect(filled.usedBytes - before.usedBytes).toBe(400_000 * 20);
    expect(filled.limitBytes).toBe(GiB);

    const b = await native.fetchOctreeTilesBatch(meta.octreeId, ids);
    expect(Buffer.compare(Buffer.from(a.payload), Buffer.from(b.payload))).toBe(0);
    expect(native.getCacheStats().usedBytes).toBe(filled.usedBytes); // served from cache, nothing added

    const squeezed = native.setCacheBudget(1024 * 1024);
    expect(squeezed.usedBytes).toBeLessThanOrEqual(1024 * 1024);
    expect(squeezed.evictions).toBeGreaterThan(filled.evictions);
    const c = await native.fetchOctreeTilesBatch(meta.octreeId, ids);
    expect(Buffer.compare(Buffer.from(a.payload), Buffer.from(c.payload))).toBe(0);
    expect(native.getCacheStats().usedBytes).toBeLessThanOrEqual(1024 * 1024);

    native.setCacheBudget(GiB);
    await native.fetchOctreeTilesBatch(meta.octreeId, ids);
    // (removeCloud first: its KD-cache purge may register that cache lazily.)
    expect(native.removeCloud(cloud.id)).toBe(true);
    const held = native.getCacheStats();
    expect(held.usedBytes - before.usedBytes).toBe(400_000 * 20);
    expect(native.removeOctree(meta.octreeId)).toBe(true);
    const after = native.getCacheStats();
    expect(after.caches).toBe(held.caches - 1);
    expect(after.usedBytes).toBe(held.usedBytes - 400_000 * 20);
  });
});

describe('H-09 review: the renderer re-applies the budget after an engine restart', () => {
  it('sends the budget now and after every restart, not on other events, and stops on unsubscribe', async () => {
    const sent: number[] = [];
    let listener: ((ev: EngineEvent) => void) | null = null;
    const api = {
      setCacheBudget: (bytes: number) => {
        sent.push(bytes);
        return Promise.resolve({ limitBytes: bytes, usedBytes: 0, evictions: 0, caches: 0 });
      },
      onEngineEvent: (cb: (ev: EngineEvent) => void) => {
        listener = cb;
        return () => {
          listener = null;
        };
      },
    };
    const off = keepEngineCacheBudget(api, 700 * 1024 * 1024);
    expect(sent).toEqual([700 * 1024 * 1024]);
    listener!({ type: 'unavailable', reason: 'x' } as EngineEvent);
    expect(sent.length).toBe(1);
    listener!({ type: 'restarted', reason: 'crash', generation: 2 });
    expect(sent).toEqual([700 * 1024 * 1024, 700 * 1024 * 1024]);
    off();
    expect(listener).toBeNull();
  });
});
