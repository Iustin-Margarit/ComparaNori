import { afterEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  CLOUD_EXPORT_FORMATS,
  CACHE_EXT,
  cloudExportFiltersFor,
  cloudSaveFileName,
  defaultCloudExportExt,
  scalarFieldsNotSaved,
} from '../src/shared/appIdentity';
import { handleAppKeyDown } from '../src/ui/shortcuts';
import { useSceneStore } from '../src/ui/stores/sceneStore';

// 11.0a: Save writes industry formats; the app's own cache is an optional extra.
describe('11.0a: Save writes industry formats', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    useSceneStore.setState({ entities: {}, rootOrder: [], selectedIds: [], logs: [] });
  });

  it('starts on the format the cloud came from, else the nearest standard', () => {
    expect(defaultCloudExportExt('C:/scans/autzen.laz')).toBe('laz');
    expect(defaultCloudExportExt('C:/scans/Station018.E57')).toBe('e57');
    expect(defaultCloudExportExt('C:/scans/sw1.ptx')).toBe('e57');
    expect(defaultCloudExportExt('C:/scans/sw1-pc.txt')).toBe('xyz');
    expect(defaultCloudExportExt('C:/scans/cloud_bin_0.pcd')).toBe('pcd');
    expect(defaultCloudExportExt('')).toBe('laz');
    expect(defaultCloudExportExt(`C:/cache/x.${CACHE_EXT}`)).toBe('laz');
  });

  it('lists LAS/LAZ first and never offers the cache in the Save dialog', () => {
    expect(CLOUD_EXPORT_FORMATS[0].extensions).toEqual(['las', 'laz']);
    expect(CLOUD_EXPORT_FORMATS.flatMap((f) => f.extensions)).toEqual(['las', 'laz', 'e57', 'ply', 'xyz', 'pcd']);
    const main = readFileSync('src/main/index.ts', 'utf8');
    expect(main).toMatch(/cloudExportFiltersFor\(defaultName\)/);
  });

  it('Ctrl+S saves the selected cloud through the standard-format dialog', async () => {
    const saveGisDialog = vi.fn(async () => 'C:/out/autzen.laz');
    // 11.0 review F-02: the save must be bound to its job (cancel token + native progress).
    const calls: string[] = [];
    const bindNextCall = vi.fn((jobId: string) => calls.push(`bind:${jobId}`));
    const saveCloudFile = vi.fn(async () => {
      calls.push('save');
      return { elapsedMs: 5 };
    });
    vi.stubGlobal('window', { cnori: { saveGisDialog, saveCloudFile, bindNextCall } });
    const id = 'ent-save';
    useSceneStore.setState({
      entities: {
        [id]: {
          id, kind: 'pointcloud', name: 'autzen', parentId: null, visible: true, expanded: true, cloudId: 7,
          octreeMeta: null, cloudSummary: { sourcePath: 'C:/data/autzen.laz' } as never, labels: [],
          transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], display: {} as never,
        },
      },
      rootOrder: [id],
      selectedIds: [id],
    });
    let prevented = false;
    const handled = handleAppKeyDown({
      key: 's', ctrlKey: true, metaKey: false, shiftKey: false, altKey: false, target: null,
      preventDefault: () => { prevented = true; },
    });
    expect(handled).toBe(true);
    expect(prevented).toBe(true);
    await vi.waitFor(() => expect(saveCloudFile).toHaveBeenCalledWith(7, 'C:/out/autzen.laz', true));
    expect(saveGisDialog).toHaveBeenCalledWith('autzen.laz', 'cloud');
    expect(calls).toHaveLength(2);
    expect(calls[0]).toMatch(/^bind:/);
    expect(calls[1]).toBe('save');
  });

  it('11.0 review round 2 F-01: Save As from the DB Tree menu saves the right-clicked cloud', async () => {
    const saveGisDialog = vi.fn(async () => 'C:/out/b.e57');
    const saveCloudFile = vi.fn(async () => ({ elapsedMs: 1 }));
    vi.stubGlobal('window', { cnori: { saveGisDialog, saveCloudFile, bindNextCall: vi.fn() } });
    const base = {
      parentId: null, visible: true, expanded: true, octreeMeta: null, labels: [],
      transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], display: {} as never,
    };
    useSceneStore.setState({
      entities: {
        a: { ...base, id: 'a', kind: 'pointcloud', name: 'a', cloudId: 1, cloudSummary: { sourcePath: 'C:/a.laz' } as never },
        b: { ...base, id: 'b', kind: 'pointcloud', name: 'b', cloudId: 2, cloudSummary: { sourcePath: 'C:/b.e57' } as never },
      } as never,
      rootOrder: ['a', 'b'],
      selectedIds: ['a', 'b'],
    });
    const { saveSelectedAction } = await import('../src/ui/actions/workspaceActions');
    await saveSelectedAction('b');
    expect(saveGisDialog).toHaveBeenCalledWith('b.e57', 'cloud');
    expect(saveCloudFile).toHaveBeenCalledWith(2, 'C:/out/b.e57', true);
    const tree = readFileSync('src/ui/components/SceneTreePanel.tsx', 'utf8');
    expect(tree).toMatch(/void saveSelectedAction\(ent\.id\)/);
    expect(tree).toMatch(/void saveSelectedCnoriAction\(ent\.id\)/);
  });

  it('the GeoRecon Export button saves like every other Save: as a job, without a doubled extension', () => {
    const panel = readFileSync('src/ui/components/GeoReconPanel.tsx', 'utf8');
    expect(panel).toContain('void saveSelectedAction(activeCloud.id)');
    expect(panel).not.toContain('saveCloudFile');
  });

  it('BL-118: a save says which scalar fields the chosen format leaves out', async () => {
    const all = ['GpsTime', 'Classification', 'C2C distance', 'TimeStamp'];
    // Every writer stores them now (native/tests/test_scalar_fields_bl118.cpp); a new format must be added here.
    for (const ext of ['las', 'LAZ', 'ply', 'e57', 'pcd', 'xyz']) expect(scalarFieldsNotSaved(ext, all)).toEqual([]);
    expect(scalarFieldsNotSaved('ptx', all)).toEqual(all);

    let target = 'C:/out/a.ptx';
    vi.stubGlobal('window', {
      cnori: { saveGisDialog: async () => target, saveCloudFile: async () => ({ elapsedMs: 1 }), bindNextCall: vi.fn() },
    });
    useSceneStore.setState({
      logs: [],
      entities: {
        a: {
          id: 'a', kind: 'pointcloud', name: 'a', cloudId: 1, parentId: null, visible: true, expanded: true,
          octreeMeta: null, labels: [], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], display: {},
          cloudSummary: { sourcePath: 'C:/a.las', scalarFieldNames: ['Classification', 'C2C distance'] },
        },
      } as never,
      rootOrder: ['a'],
      selectedIds: ['a'],
    });
    const { saveSelectedAction } = await import('../src/ui/actions/workspaceActions');
    const warnings = (): string[] => useSceneStore.getState().logs.filter((l) => l.level === 'warn').map((l) => l.message);
    await saveSelectedAction('a');
    expect(warnings()).toEqual([
      'a: .ptx does not store Classification, C2C distance. LAS, LAZ, E57, PLY, PCD and XYZ keep them.',
    ]);
    target = 'C:/out/a.las';
    await saveSelectedAction('a');
    expect(warnings()).toHaveLength(1); // the LAS holds both

    // BL-126: normals are named too, for the formats whose writer has no place for them.
    const a = useSceneStore.getState().entities.a;
    useSceneStore.setState({ logs: [], entities: { a: { ...a, cloudSummary: { ...a.cloudSummary!, hasNormals: true } } } });
    await saveSelectedAction('a');
    expect(warnings()).toEqual(['a: .las does not store normals. PLY, E57 and PCD keep them.']);
    // BL-049 / BL-051 / BL-105: a LAS copy of a LAS file says what it is without; other formats are conversions.
    useSceneStore.setState({ logs: [], entities: { a: { ...a, cloudSummary: { ...a.cloudSummary!, lasNotKept: ['nir', 'records'] } } } });
    await saveSelectedAction('a');
    expect(warnings()).toEqual(['a: the original file also has near-infrared values, extra information records. This copy does not, so keep the original.']);
    useSceneStore.setState({ logs: [], entities: { a: { ...a, cloudSummary: { ...a.cloudSummary!, hasNormals: true, lasNotKept: ['nir'] } } } });
    for (target of ['C:/out/a.ply', 'C:/out/a.e57', 'C:/out/a.pcd']) await saveSelectedAction('a');
    expect(warnings()).toEqual([]);
  });

  it('BL-114: a cloud from a reopened project is offered the format it was first opened from', async () => {
    const saveGisDialog = vi.fn(async () => null);
    vi.stubGlobal('window', { cnori: { saveGisDialog } });
    useSceneStore.setState({
      entities: {
        a: {
          id: 'a', kind: 'pointcloud', name: 'a', cloudId: 1, parentId: null, visible: true, expanded: true,
          octreeMeta: null, labels: [], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], display: {},
          sourceName: 'a.e57', cloudSummary: { sourcePath: 'C:/Temp/cnori-project/a.cnori' },
        },
      } as never,
      rootOrder: ['a'],
      selectedIds: ['a'],
    });
    const { saveSelectedAction } = await import('../src/ui/actions/workspaceActions');
    await saveSelectedAction('a');
    expect(saveGisDialog).toHaveBeenCalledWith('a.e57', 'cloud');
  });

  it('11.0 review F-05: the dialog starts on the suggested format and names are not doubled', () => {
    expect(cloudExportFiltersFor('sw1.e57')[0].extensions).toEqual(['e57']);
    expect(cloudExportFiltersFor('bunny.ply')[0].extensions).toEqual(['ply']);
    expect(cloudExportFiltersFor('x.pcd').map((f) => f.extensions[0])).toEqual(['pcd', 'las', 'e57', 'ply', 'xyz']);
    expect(cloudExportFiltersFor('autzen.laz')[0].extensions).toEqual(['las', 'laz']);
    expect(cloudExportFiltersFor('noext')[0].extensions).toEqual(['las', 'laz']);
    expect(cloudSaveFileName('Station018.e57', 'e57')).toBe('Station018.e57');
    expect(cloudSaveFileName('autzen.laz', 'laz')).toBe('autzen.laz');
    expect(cloudSaveFileName('sw1', 'e57')).toBe('sw1.e57');
    expect(cloudSaveFileName('scan v1.2', 'laz')).toBe('scan v1.2.laz');
  });

  it('11.0 review F-07: DB Tree menu, Command Palette and the shortcut list offer the standard Save', () => {
    const tree = readFileSync('src/ui/components/SceneTreePanel.tsx', 'utf8');
    expect(tree.indexOf('void saveSelectedAction(ent.id)')).toBeGreaterThan(0);
    expect(tree.indexOf('void saveSelectedAction(ent.id)')).toBeLessThan(tree.indexOf('void saveSelectedCnoriAction(ent.id)'));
    const pal = readFileSync('src/ui/components/CommandPalette.tsx', 'utf8');
    expect(pal.indexOf('void saveSelectedAction()')).toBeGreaterThan(0);
    expect(pal.indexOf('void saveSelectedAction()')).toBeLessThan(pal.indexOf('void saveSelectedCnoriAction()'));
    expect(readFileSync('src/ui/components/SettingsModal.tsx', 'utf8')).toMatch(/keys: 'Ctrl\+S'/);
  });

  it('toolbar, File menu and Properties all use the standard-format Save', () => {
    const tb = readFileSync('src/ui/components/MainToolbar.tsx', 'utf8');
    expect(tb).toMatch(/onClick=\{\(\) => void saveSelectedAction\(\)\}/);
    expect(tb).not.toMatch(/Save Selected Cloud as \.cnori/);
    const menu = readFileSync('src/ui/components/TitleBar.tsx', 'utf8');
    const standard = menu.indexOf('void saveSelectedAction()');
    expect(standard).toBeGreaterThan(-1);
    expect(standard).toBeLessThan(menu.indexOf('void saveSelectedCnoriAction()'));
    const insp = readFileSync('src/ui/components/InspectorPanel.tsx', 'utf8');
    expect(insp).toMatch(/title="Save \/ Export" defaultOpen/);
  });
});
