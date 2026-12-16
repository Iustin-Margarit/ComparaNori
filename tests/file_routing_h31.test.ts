/**
 * H-31: a `.ply` with faces opens as a mesh. `classifyFile` routes on the engine's header probe;
 * the probe itself runs through N-API on third-party files (trimesh / Blender / MeshLab).
 */
import path from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { classifyFile } from '@ui/actions/fileRouting';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import type { PlyProbe } from '@shared/ipc';

const THIRD_PARTY = path.join(__dirname, '..', 'native', 'tests', 'data', 'ply_thirdparty');

describe('H-31: file routing', () => {
  const probes: string[] = [];
  const stub = (faceCount: number) => async (p: string): Promise<PlyProbe> => {
    probes.push(p);
    return { format: 'ascii', vertexCount: 3, faceCount };
  };

  it('a .ply with faces is a mesh; without faces, or with zero, a cloud', async () => {
    expect(await classifyFile('C:/scans/Bunny.PLY', stub(948))).toBe('mesh');
    expect(await classifyFile('C:/scans/scan.ply', stub(0))).toBe('cloud');
  });

  it('other extensions do not probe', async () => {
    probes.length = 0;
    expect(await classifyFile('a.cnori', stub(1))).toBe('cnori');
    for (const f of ['a.obj', 'a.STL', 'a.gltf', 'a.glb']) expect(await classifyFile(f, stub(1))).toBe('mesh');
    for (const f of ['a.dxf', 'a.shp']) expect(await classifyFile(f, stub(1))).toBe('vector');
    for (const f of ['a.las', 'a.laz', 'a.e57', 'a.xyz', 'a.pcd', 'a.ptx']) expect(await classifyFile(f, stub(1))).toBe('cloud');
    expect(probes).toEqual([]);
  });

  it('a header the probe rejects fails the open with that error', async () => {
    await expect(
      classifyFile('broken.ply', async () => {
        throw new Error('Not a PLY file (missing \'ply\' magic)');
      })
    ).rejects.toThrow(/missing 'ply' magic/);
  });
});

describe('H-31: N-API PLY probe on third-party files', () => {
  let native: NativeAddonModule;
  beforeAll(() => {
    native = loadNativeAddon();
  });

  it('routes MeshLab / Blender / trimesh meshes to the mesh loader and point files to the cloud loader', async () => {
    const probe = (f: string) => native.probePlyAsync(path.join(THIRD_PARTY, f));
    const route = (f: string) => classifyFile(path.join(THIRD_PARTY, f), (p) => native.probePlyAsync(p));
    expect(await route('cube_blender_uv_meshlab.ply')).toBe('mesh');
    expect(await route('multi.ply')).toBe('mesh');
    expect(await route('points_emptyface.ply')).toBe('cloud');
    expect(await probe('cube_blender_uv.ply')).toEqual({ format: 'ascii', vertexCount: 24, faceCount: 6 });
    expect(await probe('tet.ply')).toEqual({ format: 'binary_little_endian', vertexCount: 4, faceCount: 4 });
    expect(await probe('points_bin.ply')).toEqual({ format: 'binary_little_endian', vertexCount: 5, faceCount: 0 });
    expect(await probe('points_ascii.ply')).toEqual({ format: 'ascii', vertexCount: 5, faceCount: 0 });

    // The mesh loader reads what the probe routed to it.
    const mesh = await native.loadMeshAsync(path.join(THIRD_PARTY, 'cube_blender_uv.ply'));
    expect(mesh.mesh.triangleCount).toBe(12);
    native.removeMesh(mesh.mesh.id);
  });

  it('rejects a path that is not a PLY', async () => {
    await expect(native.probePlyAsync(path.join(THIRD_PARTY, 'README.md'))).rejects.toThrow(/Not a PLY file/);
  });
});
