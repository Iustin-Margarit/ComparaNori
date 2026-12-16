import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createOpenRecentFileHandler, RecentFilesStore } from '../src/main/recentFiles';
import { IpcArgumentError, requireHexColor } from '../src/shared/security';

describe('Phase 10.3 — H-23 Recent Files allowlist & requireHexColor', () => {
  let tmpDir: string;
  let storeFile: string;

  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-recent-h23-'));
    storeFile = path.join(tmpDir, 'recent-files.json');
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('records valid loadable files, deduplicates, caps at maxItems, and omits deleted files', async () => {
    const f1 = path.join(tmpDir, 'scan_a.las');
    const f2 = path.join(tmpDir, 'mesh_b.glb');
    const f3 = path.join(tmpDir, 'deleted.ply');
    await fs.writeFile(f1, 'a');
    await fs.writeFile(f2, 'b');
    await fs.writeFile(f3, 'c');

    const store = new RecentFilesStore(storeFile, 3);
    await store.record([f1, f2], 1000);
    await store.record([f3], 2000);
    await store.record([f1], 3000); // moves f1 to top without duplicating

    const list1 = await store.list();
    expect(list1.map((e) => e.name)).toEqual(['scan_a.las', 'deleted.ply', 'mesh_b.glb']);
    expect(list1[0].ext).toBe('las');

    // Delete f3 from disk: list() and resolveTrusted() must omit/reject it.
    await fs.unlink(f3);
    const list2 = await store.list();
    expect(list2.map((e) => e.name)).toEqual(['scan_a.las', 'mesh_b.glb']);
    expect(await store.resolveTrusted(f3)).toBeNull();
  });

  it('H-23: rejects arbitrary paths not present in recent-files.json even if they exist on disk', async () => {
    const allowed = path.join(tmpDir, 'trusted.laz');
    const sibling = path.join(tmpDir, 'untrusted_secret.laz');
    const nonLoadable = path.join(tmpDir, 'notes.exe');
    await fs.writeFile(allowed, 'ok');
    await fs.writeFile(sibling, 'secret');
    await fs.writeFile(nonLoadable, 'exe');

    const store = new RecentFilesStore(storeFile, 8);
    await store.record([allowed, nonLoadable]);

    // Allowed file resolves to the persisted path.
    expect(await store.resolveTrusted(allowed)).toBe(allowed);
    // Existing sibling file never recorded by dialog/drop MUST be rejected!
    expect(await store.resolveTrusted(sibling)).toBeNull();
    // Non-loadable extension never recorded and rejected.
    expect(await store.resolveTrusted(nonLoadable)).toBeNull();
    // Relative / device / traversal attempts rejected.
    expect(await store.resolveTrusted('relative.las')).toBeNull();
    expect(await store.resolveTrusted('\\\\.\\PhysicalDrive0\\x.las')).toBeNull();

    // After clear(), previously trusted file is rejected too.
    await store.clear();
    expect(await store.list()).toEqual([]);
    expect(await store.resolveTrusted(allowed)).toBeNull();
  });

  it('requireHexColor accepts strict #RRGGBB and rejects malformed / injection strings', () => {
    expect(requireHexColor('#0C0E12', 'color')).toBe('#0C0E12');
    expect(requireHexColor('#ffffff', 'symbolColor')).toBe('#ffffff');
    expect(requireHexColor('#38BdF8', 'color')).toBe('#38BdF8');

    for (const bad of [
      '',
      '#fff',
      '#12345678',
      '0C0E12',
      'rgb(0,0,0)',
      '#0C0E12; alert(1)',
      '#GGGGGG',
      null,
      42,
    ]) {
      expect(() => requireHexColor(bad, 'color')).toThrow(IpcArgumentError);
    }
  });

  it('OPEN_RECENT_FILE handler refuses unrecorded paths and never calls grantRead (10.3 review #8)', async () => {
    const allowed = path.join(tmpDir, 'approved.las');
    const unrecorded = path.join(tmpDir, 'secret_existing.las');
    await fs.writeFile(allowed, 'ok');
    await fs.writeFile(unrecorded, 'do-not-grant');

    const store = new RecentFilesStore(storeFile, 8);
    await store.record([allowed]);

    const grantRead = vi.fn(async (_paths: readonly string[]) => {});
    const handler = createOpenRecentFileHandler(store, grantRead, false);

    // 1. Existing file NOT in recent-files.json -> returns null & NEVER grants read!
    expect(await handler(unrecorded)).toBeNull();
    expect(grantRead).not.toHaveBeenCalled();

    // 2. Non-string argument -> throws IpcArgumentError & NEVER grants read!
    await expect(handler(12345)).rejects.toThrow(IpcArgumentError);
    expect(grantRead).not.toHaveBeenCalled();

    // 3. Recorded file -> resolves & grants exactly once with the stored path.
    expect(await handler(allowed)).toBe(allowed);
    expect(grantRead).toHaveBeenCalledTimes(1);
    expect(grantRead).toHaveBeenCalledWith([allowed]);
  });
});
