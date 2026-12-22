/**
 * BL-113: a batch export into a folder never replaces files that are already there unasked (the
 * folder is often the one the scans came from), and keeps names that only look like they end in a
 * file extension.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { planBatchExportNames } from '../src/main/batchExport';
import { cloudSaveFileName, meshSaveFileName } from '@shared/appIdentity';

const cloud = (name: string, ext = 'laz') => ({ name, kind: 'pointcloud' as const, ext });
const mesh = (name: string, ext = 'obj') => ({ name, kind: 'mesh' as const, ext });

describe('BL-113: batch export file names', () => {
  it('names each item after itself, dropping only a real file extension', () => {
    const { names, conflicts } = planBatchExportNames(
      [cloud('site.laz'), cloud('scan.extract'), cloud('wall_0.25', 'e57'), mesh('bunny.ply', 'glb'), mesh('part.v2')],
      [],
      'keep-both'
    );
    expect(names).toEqual(['site.laz', 'scan.extract.laz', 'wall_0.25.e57', 'bunny.glb', 'part.v2.obj']);
    expect(conflicts).toEqual([]);
  });

  it('two items never get the same name (Windows ignores case)', () => {
    const items = [cloud('Scan'), cloud('scan.las'), cloud('SCAN')];
    for (const policy of ['keep-both', 'replace'] as const) {
      expect(planBatchExportNames(items, [], policy).names).toEqual(['Scan.laz', 'scan_2.laz', 'SCAN_3.laz']);
    }
  });

  it('reports the files an export would replace, and keep-both leaves them alone', () => {
    const items = [cloud('site.laz'), cloud('new'), cloud('site')];
    const onDisk = ['SITE.LAZ', 'site_2.laz', 'other.laz'];
    const replace = planBatchExportNames(items, onDisk, 'replace');
    expect(replace.names).toEqual(['site.laz', 'new.laz', 'site_2.laz']);
    expect(replace.conflicts).toEqual(['SITE.LAZ', 'site_2.laz']);

    const keep = planBatchExportNames(items, onDisk, 'keep-both');
    expect(keep.names).toEqual(['site_3.laz', 'new.laz', 'site_4.laz']);
    const lower = onDisk.map((f) => f.toLowerCase());
    for (const n of keep.names) expect(lower).not.toContain(n.toLowerCase());
  });

  it('single and batch saves name files by the same rule', () => {
    expect(cloudSaveFileName('scan.extract', 'laz')).toBe('scan.extract.laz');
    expect(cloudSaveFileName('autzen.laz', 'e57')).toBe('autzen.e57');
    expect(meshSaveFileName('bunny.PLY', 'obj')).toBe('bunny.obj');
    expect(meshSaveFileName('wall_0.25', 'obj')).toBe('wall_0.25.obj');
  });

  it('the main process asks before it replaces anything', () => {
    const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8');
    const handler = main.slice(main.indexOf('CHOOSE_BATCH_EXPORT_PATHS'), main.indexOf('SET_DIRTY_STATE'));
    expect(handler).toMatch(/fs\.readdir\(directory\)/);
    expect(handler.indexOf('showMessageBox')).toBeGreaterThan(0);
    expect(handler.indexOf('showMessageBox')).toBeLessThan(handler.indexOf('engine.grant('));
  });
});

describe('BL-116: files opened with the app reach the page', () => {
  it('main queues them and the event carries none, so a late listener misses nothing', () => {
    const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8');
    const sends = main.match(/send\(IPC_CHANNELS\.LAUNCH_FILES[^)]*\)/g) ?? [];
    expect(sends).toEqual(['send(IPC_CHANNELS.LAUNCH_FILES)']);
    const app = readFileSync(new URL('../src/ui/App.tsx', import.meta.url), 'utf8');
    const subscribe = app.indexOf('onLaunchFiles(openWaitingLaunchFiles)');
    expect(subscribe).toBeGreaterThan(0);
    // Subscribed first, then fetched: nothing can fall between the two.
    expect(app.indexOf('openWaitingLaunchFiles();', subscribe)).toBeGreaterThan(subscribe);
  });
});
