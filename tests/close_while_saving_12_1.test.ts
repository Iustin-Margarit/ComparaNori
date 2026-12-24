/**
 * 12.1b: closing the app while a file is being written. Before, an export was lost without a
 * question (the project was not "dirty") and its partial file stayed beside the user's file.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { CloseGuard, type CloseGuardDeps } from '../src/main/closeGuard';
import { isPartialExportOf, projectDirPrefix, removePartialExports, removeStaleProjectDirs } from '../src/main/leftovers';
import { writeProjectArchive } from '../src/main/projectArchive';
import { createEngineServer } from '../src/native-host/rpc';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { PROJECT_OPEN_DIR, PROJECT_SAVE_DIR } from '../src/shared/appIdentity';
import type { EngineReply } from '../src/shared/engineProtocol';
import type { CloudSummary } from '../src/shared/ipc';

let dir = '';
beforeEach(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-close-test-'));
});
afterEach(() => fs.rm(dir, { recursive: true, force: true }));

const settle = () => new Promise((r) => setTimeout(r, 0));

function guard(over: Partial<CloseGuardDeps> = {}) {
  const did: string[] = [];
  const deps: CloseGuardDeps = {
    isSaving: () => false,
    hasUnsavedChanges: () => false,
    askSaving: async () => (did.push('ask-saving'), true),
    askUnsaved: async () => (did.push('ask-unsaved'), 'discard'),
    stopSaving: async () => void did.push('stop'),
    requestProjectSave: () => void did.push('save-project'),
    close: () => void did.push('close'),
    ...over,
  };
  return { guard: new CloseGuard(deps), did };
}

describe('12.1b: the question before closing', () => {
  it('closes at once when nothing is being saved and nothing is unsaved', () => {
    const { guard: g, did } = guard();
    expect(g.mayClose()).toBe(true);
    expect(did).toEqual([]);
  });

  it('asks while a file is being written, although the project is saved', async () => {
    const { guard: g, did } = guard({ isSaving: () => true });
    expect(g.mayClose()).toBe(false);
    expect(g.mayClose()).toBe(false); // a second click while the question is open asks nothing new
    await settle();
    expect(did).toEqual(['ask-saving', 'stop', 'close']);
    expect(g.mayClose()).toBe(true);
  });

  it('stays open, with the writer untouched, on Keep Open', async () => {
    const { guard: g, did } = guard({ isSaving: () => true, askSaving: async () => false, hasUnsavedChanges: () => true });
    g.mayClose();
    await settle();
    expect(did).toEqual([]);
    expect(g.mayClose()).toBe(false); // it asks again next time
  });

  it('then asks about unsaved changes too; Cancel stops nothing', async () => {
    const { guard: g, did } = guard({ isSaving: () => true, hasUnsavedChanges: () => true, askUnsaved: async () => 'cancel' });
    g.mayClose();
    await settle();
    expect(did).toEqual(['ask-saving']);
    const save = guard({ hasUnsavedChanges: () => true, askUnsaved: async () => 'save' });
    save.guard.mayClose();
    await settle();
    expect(save.did).toEqual(['save-project']);
  });
});

describe('12.1b: the engine host tells what it writes and can stop it', () => {
  it('counts a running export, cancels it and leaves no partial file', async () => {
    const counts: number[] = [];
    const native = loadNativeAddon();
    const server = createEngineServer(native, { onWriting: (n) => counts.push(n) });
    const replies: EngineReply[] = [];
    const call = async (method: string, args: unknown[], uiJobId?: string): Promise<EngineReply> => {
      const rpcId = replies.length + 1000;
      await server.handle({ postMessage: (m) => void replies.push(m) }, { kind: 'call', rpcId, method: method as never, args, uiJobId });
      return replies.find((r) => r.kind === 'result' && r.rpcId === rpcId)!;
    };
    const made = await call('generateSyntheticCloud', [{ pointCount: 2_000_000 }]);
    const id = ((made as { value: { cloud: CloudSummary } }).value.cloud).id;
    expect(counts).toEqual([]);

    const out = path.join(dir, 'big.laz');
    server.grant(out, 'write');
    const saving = call('saveCloudFile', [id, out, true], 'job-1');
    expect(counts).toEqual([1]);
    const partial = async (): Promise<boolean> => (await fs.readdir(dir)).some((n) => isPartialExportOf(n, process.pid));
    await vi.waitFor(async () => expect(await partial()).toBe(true), { interval: 2 });
    server.stopWriting();
    expect(await saving).toMatchObject({ ok: false, error: expect.stringContaining('[cancelled]') });
    expect(counts).toEqual([1, 0]);
    expect(await fs.readdir(dir)).toEqual([]);
    // The next file of a batch export is not started.
    expect(await call('saveCloudFile', [id, out, true], 'job-2')).toMatchObject({ ok: false });
    expect(await fs.readdir(dir)).toEqual([]);
    native.removeCloud(id);
  }, 30_000);
});

describe('12.1b: nothing unfinished is left behind', () => {
  it('removes the partial exports of one engine process only', async () => {
    const names = ['.big.4242-1.cnori-tmp.laz', '.a b.v2.4242-17.cnori-tmp.e57', '.big.4243-1.cnori-tmp.laz', 'big.laz', '.big.4242-1.laz', 'x.4242-1.cnori-tmp.laz'];
    for (const n of names) await fs.writeFile(path.join(dir, n), 'x');
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    expect(removePartialExports([dir, dir, path.join(dir, 'gone')], 4242).map((p) => path.basename(p)).sort()).toEqual(
      ['.a b.v2.4242-17.cnori-tmp.e57', '.big.4242-1.cnori-tmp.laz']
    );
    warn.mockRestore();
    expect((await fs.readdir(dir)).sort()).toEqual(names.slice(2).sort());
  });

  it('removes project folders of dead app processes at startup, and nothing else', async () => {
    const keep = [`${projectDirPrefix(PROJECT_SAVE_DIR, 7)}abc123`, `${PROJECT_OPEN_DIR}Ab12Cd`, 'cnori-proj-test-9-x', 'holiday'];
    const stale = [`${projectDirPrefix(PROJECT_SAVE_DIR, 8)}abc123`, `${projectDirPrefix(PROJECT_OPEN_DIR, 9)}zzz`];
    for (const n of [...keep, ...stale]) {
      await fs.mkdir(path.join(dir, n));
      await fs.writeFile(path.join(dir, n, 'a.cnori'), 'x');
    }
    expect((await removeStaleProjectDirs(dir, (pid) => pid === 7)).sort()).toEqual(stale.sort());
    expect((await fs.readdir(dir)).sort()).toEqual(keep.sort());
    expect(await removeStaleProjectDirs(path.join(dir, 'gone'))).toEqual([]);
  });

  it('a project save stopped by closing keeps the old project and removes its temporary file', async () => {
    const out = path.join(dir, 'site.cnoriproj');
    await fs.writeFile(out, 'old project');
    const asset = path.join(dir, 'a.cnori');
    await fs.writeFile(asset, Buffer.alloc(1024));
    const stop = new AbortController();
    stop.abort(new Error('closing'));
    await expect(writeProjectArchive(out, [{ name: 'manifest.json', data: Buffer.from('{}') }, { name: 'assets/a.cnori', filePath: asset }], stop.signal)).rejects.toThrow('closing');
    expect(await fs.readFile(out, 'utf8')).toBe('old project');
    expect((await fs.readdir(dir)).sort()).toEqual(['a.cnori', 'site.cnoriproj']);
  });
});
