/**
 * H-05 / ADR-0002 acceptance: operations read immutable snapshots and commit new versions.
 * Runs transforms concurrently with readers and derived-result workers through the real addon.
 */
import { describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';

const CONFLICT = /changed by another operation/;
const shiftX = (dx: number) => [1, 0, 0, dx, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

describe('Versioned clouds and meshes (H-05, ADR-0002)', () => {
  it('lands every one of N concurrent transforms on a cloud (delta ops rebase on conflict)', async () => {
    const native = loadNativeAddon();
    const { cloud } = await native.generateSyntheticCloudAsync({ pointCount: 200_000 }).promise;
    const minX0 = cloud.localBounds.minX;
    const results = await Promise.all(Array.from({ length: 10 }, () => native.applyTransformToCloud(cloud.id, shiftX(1))));
    const versions = results.map((r) => r.version).sort((a, b) => a - b);
    expect(new Set(versions).size).toBe(10); // each commit produced its own version
    const head = native.listClouds().find((c) => c.id === cloud.id)!;
    expect(head.version).toBe(cloud.version + 10);
    expect(head.localBounds.minX).toBeCloseTo(minX0 + 10, 3);
    native.removeCloud(cloud.id);
  });

  it('a derived result computed on an old snapshot is rejected, never written over a newer version', async () => {
    const native = loadNativeAddon();
    const { cloud } = await native.generateSyntheticCloudAsync({ pointCount: 300_000 }).promise;
    const minX0 = cloud.localBounds.minX;
    // Normals snapshot v1 at call time; the transform commits v2 while normals are computed.
    const normals = native.estimateNormalsAsync(cloud.id, { model: 'plane', useKnn: true, k: 12, orient: '+z' });
    const moved = native.applyTransformToCloud(cloud.id, shiftX(5));
    const [n, t] = await Promise.allSettled([normals, moved]);
    expect(t.status).toBe('fulfilled');

    const head = native.listClouds().find((c) => c.id === cloud.id)!;
    expect(head.localBounds.minX).toBeCloseTo(minX0 + 5, 3); // the transform is never lost
    if (n.status === 'rejected') {
      expect(String(n.reason)).toMatch(CONFLICT);
      expect(head.hasNormals).toBe(false);
      expect(head.version).toBe(cloud.version + 1);
    } else {
      // Normals won the race: the transform rebased onto the cloud with normals.
      expect(head.hasNormals).toBe(true);
      expect(head.version).toBe(cloud.version + 2);
    }
    native.removeCloud(cloud.id);
  });

  it('mesh readers see either the old or the new vertices, never a mix, while a transform commits', async () => {
    const native = loadNativeAddon();
    const mesh = await native.createDemoMesh('icosphere', 5, 4, 'H05Sphere');
    const reads = Array.from({ length: 6 }, () => native.getMeshBuffers(mesh.id));
    const moved = native.applyTransformToMesh(mesh.id, shiftX(100), false);
    const all = await Promise.all([moved, ...reads]);
    for (const buf of all.slice(1) as Awaited<ReturnType<typeof native.getMeshBuffers>>[]) {
      expect(buf.vertexCount).toBe(mesh.vertexCount);
      let near = 0;
      for (let v = 0; v < buf.vertexCount; ++v) if (buf.vertices[v * 10] < 50) ++near;
      expect([0, buf.vertexCount]).toContain(near);
    }
    native.removeMesh(mesh.id);
  });

  it('C2M after a mesh transform measures against the moved mesh (BVH is per version)', async () => {
    const native = loadNativeAddon();
    const mesh = await native.createDemoMesh('icosphere', 5, 3, 'H05C2M');
    const { cloud } = await native.samplePointsOnMeshAsync(mesh.id, 2_000, 7);

    const before = await native.computeC2MDistanceAsync(mesh.id, cloud.id, { signedDistance: false });
    expect(before.ok).toBe(true);
    expect(Math.abs(before.mean)).toBeLessThan(0.05); // samples lie on the surface

    await native.applyTransformToMesh(mesh.id, shiftX(30), false);
    const after = await native.computeC2MDistanceAsync(mesh.id, cloud.id, { signedDistance: false });
    expect(after.ok).toBe(true);
    // Every sample is at least 30 - 2*5 = 20 away from the moved sphere's surface.
    expect(after.minVal).toBeGreaterThan(19.9);
    native.removeCloud(cloud.id);
    native.removeMesh(mesh.id);
  });
  it('H-28: undo / redo of a destructive edit move the head between retained versions', async () => {
    const native = loadNativeAddon();
    const { cloud } = await native.generateSyntheticCloudAsync({ pointCount: 150_000 }).promise;
    const before = native.getRegistryStats();
    const minX0 = cloud.localBounds.minX;
    const moved = await native.applyTransformToCloud(cloud.id, shiftX(7));
    const withNormals = await native.estimateNormalsAsync(cloud.id, { model: 'plane', useKnn: true, k: 10, orient: '+z' });
    expect(withNormals.cloud.hasNormals).toBe(true);
    expect(native.getRegistryStats().retainedVersions).toBe(before.retainedVersions + 2);

    // Undo the normals, then the transform: the original snapshot is the head again.
    const undoNormals = native.restoreCloudVersion(cloud.id, moved.version);
    expect(undoNormals.version).toBe(moved.version);
    expect(undoNormals.hasNormals).toBe(false);
    const original = native.restoreCloudVersion(cloud.id, cloud.version);
    expect(original.localBounds.minX).toBeCloseTo(minX0, 4);
    // Redo both.
    expect(native.restoreCloudVersion(cloud.id, moved.version).localBounds.minX).toBeCloseTo(minX0 + 7, 3);
    const redone = native.restoreCloudVersion(cloud.id, withNormals.cloud.version);
    expect(redone.hasNormals).toBe(true);
    expect(native.listClouds().find((c) => c.id === cloud.id)!.version).toBe(withNormals.cloud.version);

    // A released version cannot be restored; the message names the RAM budget.
    expect(native.releaseCloudVersions(cloud.id, [cloud.version, 123456])).toBe(1);
    expect(() => native.restoreCloudVersion(cloud.id, cloud.version)).toThrow(/RAM budget/);
    expect(() => native.restoreCloudVersion(cloud.id, 0)).toThrow();
    native.removeCloud(cloud.id);
    expect(native.getRegistryStats().retainedVersions).toBe(before.retainedVersions);
  });
});
