import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { extractProjectArchive, writeProjectArchive } from '../src/main/projectArchive';
import { extractLaunchFileArgs, isSafeArchiveEntryName } from '@shared/security';
import { collectSaveableEntityIds, useSceneStore } from '@ui/stores/sceneStore';
import { newSceneAction } from '@ui/actions/projectActions';

const UNIT_BOUNDS = { minX: -1, minY: -1, minZ: -1, maxX: 1, maxY: 1, maxZ: 1, valid: true };

const MOCK_MESH = {
  id: 1,
  name: 'Demo_Icosphere',
  sourcePath: '',
  vertexCount: 642,
  triangleCount: 1280,
  hasNormals: true,
  hasRgb: false,
  globalShift: [0, 0, 0] as [number, number, number],
  localBounds: UNIT_BOUNDS,
  globalBounds: UNIT_BOUNDS,
  surfaceArea: 12.56,
  signedVolume: 4.18,
  scalarFields: [],
  memoryBytes: 64000,
};

const MOCK_OCTREE = {
  octreeId: 10,
  name: 'ScanA',
  sourcePath: '',
  totalPoints: 1000,
  nodeCount: 1,
  maxDepth: 1,
  payloadBytes: 20000,
  rootSize: 2,
  isMmapBacked: false,
  hasRgb: true,
  hasIntensity: false,
  hasNormals: false,
  globalShift: [0, 0, 0] as [number, number, number],
  localBounds: UNIT_BOUNDS,
  scalarMin: 0,
  scalarMax: 1,
  nodes: [],
};

describe('Single-file .cnoriproj archive (write & untrusted-input extraction)', () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-proj-test-'));
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('round-trips manifest + binary assets losslessly', async () => {
    const binA = Buffer.alloc(4096);
    for (let i = 0; i < binA.length; i++) binA[i] = (i * 37) & 0xff;
    const binAFile = path.join(tmpDir, 'src_a.cnori');
    await fs.writeFile(binAFile, binA);

    const outPath = path.join(tmpDir, 'workspace.cnoriproj');
    const manifest = JSON.stringify({ formatVersion: 1, entities: [{ id: 'e1' }] });
    const written = await writeProjectArchive(outPath, [
      { name: 'manifest.json', data: Buffer.from(manifest, 'utf8') },
      { name: 'assets/a_0_e1.cnori', filePath: binAFile },
    ]);
    expect(written.fileBytes).toBeGreaterThan(binA.length);

    const extractDir = path.join(tmpDir, 'extracted');
    const extracted = await extractProjectArchive(outPath, extractDir);
    expect(extracted.manifestJson).toBe(manifest);
    const outBin = await fs.readFile(extracted.extractedPaths['assets/a_0_e1.cnori']);
    expect(outBin.equals(binA)).toBe(true);
  });

  it('rejects bad magic, truncated files, and path-traversal entries', async () => {
    const badPath = path.join(tmpDir, 'bad.cnoriproj');
    await fs.writeFile(badPath, Buffer.from('NOT_A_PROJECT_FILE_1234567890'));
    await expect(extractProjectArchive(badPath, path.join(tmpDir, 'out1'))).rejects.toThrow(/bad magic/i);

    await expect(
      writeProjectArchive(path.join(tmpDir, 'evil.cnoriproj'), [
        { name: '../escape.txt', data: Buffer.from('x') },
      ])
    ).rejects.toThrow(/Unsafe project entry name/i);

    expect(isSafeArchiveEntryName('manifest.json')).toBe(true);
    expect(isSafeArchiveEntryName('assets/a_0_ent1.cnori')).toBe(true);
    expect(isSafeArchiveEntryName('../etc/passwd')).toBe(false);
    expect(isSafeArchiveEntryName('/abs/path')).toBe(false);
    expect(isSafeArchiveEntryName('assets\\win.cnori')).toBe(false);
  });
});

describe('Desktop UX: Open With launch args, folder Save, dirty flag & New Scene', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
  });

  it('extractLaunchFileArgs filters flags and accepts valid 3D/project extensions', () => {
    const devArgv = [
      'electron.exe',
      '.',
      '--force_high_performance_gpu',
      'C:\\scans\\site.laz',
      'C:\\scans\\work.cnoriproj',
      'C:\\scans\\notes.exe',
    ];
    expect(extractLaunchFileArgs(devArgv, false)).toEqual([
      'C:\\scans\\site.laz',
      'C:\\scans\\work.cnoriproj',
    ]);

    const packagedArgv = ['ComparaNori.exe', 'C:\\scans\\campus.e57', '--user-data-dir=foo'];
    expect(extractLaunchFileArgs(packagedArgv, true)).toEqual(['C:\\scans\\campus.e57']);
  });

  it('collectSaveableEntityIds expands nested folders and skips empty folders', () => {
    const store = useSceneStore.getState();
    const meshId = store.addMeshEntity({ name: 'Demo_Icosphere', meshSummary: MOCK_MESH, recordUndo: false });
    const cloudId = store.addPointCloudEntity({
      name: 'ScanA',
      cloudId: 42,
      octreeMeta: MOCK_OCTREE,
      recordUndo: false,
    });
    const innerFolder = store.createGroup('Inner', [meshId]);
    const outerFolder = store.createGroup('Group1', [innerFolder, cloudId]);
    const emptyFolder = store.createGroup('Empty', []);

    const st = useSceneStore.getState();
    expect(collectSaveableEntityIds(st.entities, [emptyFolder])).toEqual([]);
    expect(collectSaveableEntityIds(st.entities, [innerFolder])).toEqual([meshId]);
    expect(collectSaveableEntityIds(st.entities, [outerFolder]).sort()).toEqual([meshId, cloudId].sort());
  });

  it('tracks projectDirty automatically and clears cleanly on newSceneAction', () => {
    expect(useSceneStore.getState().projectDirty).toBe(false);

    useSceneStore.getState().addMeshEntity({ name: 'Demo_Icosphere', meshSummary: MOCK_MESH, recordUndo: false });
    expect(useSceneStore.getState().projectDirty).toBe(true);

    useSceneStore.getState().setProjectState(false, 'C:\\tmp\\demo.cnoriproj');
    expect(useSceneStore.getState().projectDirty).toBe(false);
    expect(useSceneStore.getState().currentProjectPath).toBe('C:\\tmp\\demo.cnoriproj');

    const ok = newSceneAction({ skipConfirm: true });
    expect(ok).toBe(true);
    expect(Object.keys(useSceneStore.getState().entities)).toHaveLength(0);
    expect(useSceneStore.getState().projectDirty).toBe(false);
    expect(useSceneStore.getState().currentProjectPath).toBeNull();
  });
});
