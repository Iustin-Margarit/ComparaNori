import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { decodeTilePoint } from '../src/engine/webgpu/tileSlabs';

describe('Native C++20 Node-API addon (Phase 0 + Phase 1 + Phase 2 + Phase 3)', () => {
  it('loads cnori_native.node and reports valid CPU/SIMD/RAM metadata', () => {
    const native = loadNativeAddon();
    const info = native.getSystemInfo();

    expect(info.cpuBrand.length).toBeGreaterThan(0);
    expect(info.logicalCores).toBeGreaterThanOrEqual(1);
    expect(info.totalRamBytes).toBeGreaterThan(0);
    expect(info.isa.sse2).toBe(true);
    // Help > About shows it: it must follow a new release.
    expect(info.addonVersion).toBe(JSON.parse(fs.readFileSync('package.json', 'utf8')).version);
    if (process.platform === 'win32') {
      expect(info.crtStatic).toBe(true);
    }
  });

  it('computes exact min/max over Float32Array via SIMD dispatch', () => {
    const native = loadNativeAddon();
    const arr = new Float32Array(100_013);
    let expectedMin = Infinity;
    let expectedMax = -Infinity;
    for (let i = 0; i < arr.length; ++i) {
      const val = Math.sin(i * 0.013) * 1000.0;
      arr[i] = val;
      if (arr[i] < expectedMin) expectedMin = arr[i];
      if (arr[i] > expectedMax) expectedMax = arr[i];
    }
    arr[517] = Number.NaN;

    const res = native.computeMinMax(arr);
    expect(res.valid).toBe(true);
    expect(res.count).toBe(arr.length);
    expect(res.min).toBe(expectedMin);
    expect(res.max).toBe(expectedMax);
    expect(['scalar', 'avx2']).toContain(res.simdPath);
  });

  it('generates synthetic cloud, saves/reloads LAZ & .cnori octree, and streams batched GPU tiles', async () => {
    const native = loadNativeAddon();
    const synRes = await native.generateSyntheticCloudAsync({
      pointCount: 80_000,
      includeRgb: true,
      includeIntensity: true,
    }).promise;
    expect(synRes.cloud.pointCount).toBe(80_000);

    const octRes = await native.buildOctreeAsync(synRes.cloud.id, {
      maxNodePoints: 16_384,
      internalLodPoints: 8_192,
    }).promise;
    expect(octRes.meta.totalPoints).toBe(80_000);
    expect(octRes.meta.nodeCount).toBeGreaterThan(1);

    // Stream root + first 2 children in a single batch IPC payload
    const idsToFetch = octRes.meta.nodes.slice(0, 3).map((n) => n.id);
    const batch = await native.fetchOctreeTilesBatch(octRes.meta.octreeId, Uint32Array.from(idsToFetch));
    expect(batch.pointCounts.length).toBe(idsToFetch.length);
    let expectedBytes = 0;
    for (let i = 0; i < idsToFetch.length; ++i) {
      expect(batch.pointCounts[i]).toBe(octRes.meta.nodes[i].pointCount);
      expectedBytes += batch.pointCounts[i] * 16; // H-22 quantized tiles
    }
    expect(batch.payload.byteLength).toBe(expectedBytes);
    expect(batch.quant.length).toBe(idsToFetch.length * 6);
    for (let i = 0; i < idsToFetch.length; ++i) {
      const n = octRes.meta.nodes[i];
      // the tile's min lies inside the node's bounding sphere, and steps are finite and >= 0
      const d = Math.hypot(batch.quant[i * 6] - n.cx, batch.quant[i * 6 + 1] - n.cy, batch.quant[i * 6 + 2] - n.cz);
      expect(d).toBeLessThanOrEqual(n.radius * 1.001 + 1e-4);
      for (let a = 3; a < 6; ++a) expect(batch.quant[i * 6 + a]).toBeGreaterThanOrEqual(0);
      // The shader decode (CPU mirror) puts every point in the node, and spans exactly [min, max]:
      // a wrong bit layout would scatter points or miss the extremes.
      const count = batch.pointCounts[i];
      const tile = batch.payload.subarray(batch.byteOffsets[i], batch.byteOffsets[i] + count * 16);
      const q = batch.quant.subarray(i * 6, i * 6 + 6);
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let k = 0; k < count; ++k) {
        const p = decodeTilePoint(tile, count, k, q);
        expect(Math.hypot(p[0] - n.cx, p[1] - n.cy, p[2] - n.cz)).toBeLessThanOrEqual(n.radius * 1.001 + 1e-4);
        expect(Number.isFinite(p[4])).toBe(true);
        for (let a = 0; a < 3; ++a) {
          lo[a] = Math.min(lo[a], p[a]);
          hi[a] = Math.max(hi[a], p[a]);
        }
      }
      for (let a = 0; a < 3; ++a) {
        expect(lo[a]).toBe(q[a]);
        expect(Math.abs(hi[a] - (q[a] + (2 ** 21 - 1) * q[3 + a]))).toBeLessThanOrEqual(q[3 + a] + 1e-5);
      }
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-vitest-p2-'));
    try {
      // LAZ round-trip
      const lazPath = path.join(tmpDir, 'test.laz');
      const saveLaz = await native.saveCloudAsync(synRes.cloud.id, lazPath);
      expect(saveLaz.ok).toBe(true);
      const loadLaz = await native.loadCloudAsync(lazPath).promise;
      expect(loadLaz.clouds[0].pointCount).toBe(80_000);
      native.removeCloud(loadLaz.clouds[0].id);

      // .cnori v2 round-trip (H-27): the cloud comes back with its octree, no rebuild.
      const cnoriPath = path.join(tmpDir, 'test.cnori');
      const saveCache = await native.saveCnoriCacheAsync(octRes.meta.octreeId, cnoriPath, synRes.cloud.id);
      expect(saveCache.ok).toBe(true);
      expect(saveCache.fileBytes).toBe(fs.statSync(cnoriPath).size);
      const openCache = await native.openCnoriCacheAsync(cnoriPath);
      expect(openCache.formatVersion).toBe(2);
      expect(openCache.meta.isMmapBacked).toBe(false);
      expect(openCache.meta.totalPoints).toBe(80_000);
      expect(openCache.meta.nodeCount).toBe(octRes.meta.nodeCount);
      expect(openCache.cloud?.pointCount).toBe(80_000);
      expect(openCache.cloud?.hasRgb).toBe(synRes.cloud.hasRgb);
      expect(openCache.cloud?.hasIntensity).toBe(synRes.cloud.hasIntensity);

      const batch = await native.fetchOctreeTilesBatch(openCache.meta.octreeId, Uint32Array.from([0]));
      expect(batch.pointCounts[0]).toBe(octRes.meta.nodes[0].pointCount);
      native.removeOctree(openCache.meta.octreeId);
      native.removeCloud(openCache.cloud!.id);
    } finally {
      native.removeOctree(octRes.meta.octreeId);
      native.removeCloud(synRes.cloud.id);
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('loads real Lab 3 datasets (sw1-pc.txt and sw1.ptx) via async Node-API', async () => {
    const labsDir = path.join(process.cwd(), 'CloudCompare_LabsForTest');
    const ptxPath = path.join(labsDir, 'sw1.ptx');
    const txtPath = path.join(labsDir, 'sw1-pc.txt');
    if (!fs.existsSync(ptxPath) || !fs.existsSync(txtPath)) return;

    const native = loadNativeAddon();

    const txtRes = await native.loadCloudAsync(txtPath).promise;
    expect(txtRes.clouds[0].pointCount).toBe(5);
    const labels = native.getCloudLabels(txtRes.clouds[0].id);
    expect(labels.map((l) => l.label)).toEqual(['7', '8', '1', '4', '10']);
    native.removeCloud(txtRes.clouds[0].id);

    const ptxRes = await native.loadCloudAsync(ptxPath).promise;
    const scan = ptxRes.clouds[0];
    expect(scan.gridCols).toBe(520);
    expect(scan.gridRows).toBe(1026);
    expect(scan.hasRgb).toBe(true);

    const oct = await native.buildOctreeAsync(scan.id).promise;
    expect(oct.meta.totalPoints).toBe(scan.pointCount);
    expect(oct.meta.nodeCount).toBeGreaterThanOrEqual(8);
    native.removeOctree(oct.meta.octreeId);
    native.removeCloud(scan.id);
  });

  it('supports Phase 3 scalar histogram, Otsu filter/split, clone, merge, and 4x4 transform', async () => {
    const native = loadNativeAddon();
    const synRes = await native.generateSyntheticCloudAsync({
      pointCount: 50_000,
      seed: 123,
      includeRgb: true,
      includeIntensity: true,
    }).promise;
    const cid = synRes.cloud.id;

    try {
      const hist = await native.computeScalarHistogram(cid, 'Intensity', 64);
      expect(hist.valid).toBe(true);
      expect(hist.totalCount).toBe(50_000);
      expect(hist.bins.length).toBe(64);
      expect(hist.bins.reduce((a, b) => a + b, 0)).toBe(50_000);
      expect(hist.otsuThreshold).toBeGreaterThanOrEqual(hist.min);
      expect(hist.otsuThreshold).toBeLessThanOrEqual(hist.max);

      const splitRes = await native.filterCloudByScalarAsync(
        cid,
        'Intensity',
        hist.otsuThreshold,
        hist.max,
        true
      );
      expect(splitRes.clouds.length).toBe(2);
      expect(splitRes.clouds[0].pointCount + splitRes.clouds[1].pointCount).toBe(50_000);

      const cloned = await native.cloneCloud(splitRes.clouds[0].id, 'Cloned Inside');
      expect(cloned.pointCount).toBe(splitRes.clouds[0].pointCount);
      expect(cloned.name).toBe('Cloned Inside');

      // Translate cloned cloud by +10m along X
      const moved = await native.applyTransformToCloud(cloned.id, [
        1, 0, 0, 10,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      ]);
      expect(moved.localBounds.minX).toBeCloseTo(splitRes.clouds[0].localBounds.minX + 10, 3);

      const merged = await native.mergeClouds([splitRes.clouds[0].id, splitRes.clouds[1].id], 'Recombined');
      expect(merged.pointCount).toBe(50_000);

      native.removeCloud(merged.id);
      native.removeCloud(cloned.id);
      native.removeCloud(splitRes.clouds[0].id);
      native.removeCloud(splitRes.clouds[1].id);
    } finally {
      native.removeCloud(cid);
    }
  });

  it('supports Phase 4 octree ray picking, elevation profile, clip box, repeat-slice, and SIMD segmentation', async () => {
    const native = loadNativeAddon();
    const synRes = await native.generateSyntheticCloudAsync({
      pointCount: 60_000,
      seed: 404,
      includeRgb: true,
      includeIntensity: true,
    }).promise;
    const cid = synRes.cloud.id;
    const octRes = await native.buildOctreeAsync(cid).promise;
    const oid = octRes.meta.octreeId;

    try {
      const b = octRes.meta.localBounds;
      const cx = 0.5 * (b.minX + b.maxX);
      const cy = 0.5 * (b.minY + b.maxY);
      const cz = 0.5 * (b.minZ + b.maxZ);

      // 1. Octree Ray-Cone Picking
      const hit = await native.pickPointOctree(oid, cid, {
        rayOrigin: [cx, cy, b.maxZ + 25],
        rayDir: [0, 0, -1],
        coneTanHalfAngle: 0.15,
      });
      expect(hit.hit).toBe(true);
      expect(hit.hasCloudAttributes).toBe(true);
      expect(hit.visitedNodes).toBeGreaterThanOrEqual(1);

      // 2. 2D Elevation Profile Sampling
      const prof = await native.sampleElevationProfile(
        oid,
        [
          [b.minX, cy, cz],
          [b.maxX, cy, cz],
        ],
        2.5,
        32
      );
      expect(prof.ok).toBe(true);
      expect(prof.totalSamples).toBeGreaterThan(0);
      expect(prof.bins.length).toBe(32);

      // 3. Clipping Box Split (100% point conservation)
      const clipBox = {
        invMatrix: [
          1, 0, 0, -cx,
          0, 1, 0, -cy,
          0, 0, 1, -cz,
          0, 0, 0, 1,
        ],
        halfExtents: [6, 6, 6] as [number, number, number],
        invert: false,
      };
      const clipSplit = await native.clipCloudByBoxAsync(cid, clipBox, undefined, true);
      expect(clipSplit.clouds.length).toBe(2);
      expect(clipSplit.clouds[0].pointCount + clipSplit.clouds[1].pointCount).toBe(60_000);
      for (const c of clipSplit.clouds) native.removeCloud(c.id);

      // 4. Repeat-Slice Batch Extractor (+ Contours)
      const rslice = await native.repeatSliceCloudAsync(cid, {
        origin: [cx, cy, cz],
        axis: [0, 0, 1],
        startOffset: -4,
        endOffset: 4,
        step: 2,
        thickness: 0.8,
        extractContours: true,
      });
      expect(rslice.clouds.length).toBeGreaterThan(0);
      expect(rslice.contours.length).toBe(rslice.clouds.length);
      for (const c of rslice.clouds) native.removeCloud(c.id);

      // 5. SIMD Screen-Space Polygon Segmentation (Split)
      const vpCol = [
        0.02, 0, 0, 0,
        0, 0.02, 0, 0,
        0, 0, 0.01, 0,
        -cx * 0.02, -cy * 0.02, 0.5, 1,
      ];
      const polySeg = await native.segmentCloudPolygonAsync(cid, {
        vpColMajor: vpCol,
        polyNdcX: [-0.25, 0.25, 0.25, -0.25],
        polyNdcY: [-0.25, -0.25, 0.25, 0.25],
        depthZeroToOne: true,
        mode: 'split',
      });
      expect(polySeg.totalCount).toBe(60_000);
      expect(polySeg.selectedCount).toBeGreaterThan(0);
      expect(polySeg.bitmaskBytes).toBe(Math.ceil(60_000 / 8));
      const polySum = polySeg.clouds.reduce((acc, c) => acc + c.pointCount, 0);
      expect(polySum).toBe(60_000);
      for (const c of polySeg.clouds) native.removeCloud(c.id);

      // 6. SIMD 3D Sphere Brush Segmentation
      const brushSeg = await native.segmentCloudBrushAsync(cid, {
        strokes: [{ center: [cx, cy, cz], radius: 8.0, erase: false }],
        mode: 'split',
      });
      expect(brushSeg.selectedCount).toBeGreaterThan(0);
      expect(brushSeg.clouds.reduce((acc, c) => acc + c.pointCount, 0)).toBe(60_000);
      for (const c of brushSeg.clouds) native.removeCloud(c.id);
    } finally {
      native.removeOctree(oid);
      native.removeCloud(cid);
    }
  });

  it('supports Phase 5 Cloud DNA, subsampling, SOR/ROR/Noise, AVX2 normals, 17 geometric features, CC, Region Grow & SF Calc', async () => {
    const native = loadNativeAddon();
    const synRes = await native.generateSyntheticCloudAsync({
      pointCount: 15_000,
      seed: 505,
      includeRgb: true,
      includeIntensity: true,
    }).promise;
    const cid = synRes.cloud.id;

    try {
      // 1. Cloud DNA Auto-Tuner
      const dna = await native.computeCloudDnaAsync(cid);
      expect(dna.ok).toBe(true);
      expect(dna.spacingP50).toBeGreaterThan(0);
      expect(dna.recSorK).toBeGreaterThanOrEqual(6);

      // 2. Spatial & Random Subsampling
      const subRand = await native.subsampleCloudAsync(cid, { mode: 'random', targetCount: 4_000, seed: 7 });
      expect(subRand.cloud.pointCount).toBe(4_000);
      const subSp = await native.subsampleCloudAsync(cid, { mode: 'spatial', minDistance: dna.recSubsampleMinDist });
      expect(subSp.cloud.pointCount).toBeGreaterThan(0);
      expect(subSp.cloud.pointCount).toBeLessThanOrEqual(15_000);

      // 3. SOR Filter (split)
      const sor = await native.filterOutliersAsync(subRand.cloud.id, {
        method: 'sor',
        k: 6,
        nSigma: 1.5,
        splitOutliers: true,
      });
      expect(sor.clouds.length).toBeGreaterThanOrEqual(1);
      expect(sor.clouds.reduce((acc, c) => acc + c.pointCount, 0)).toBe(4_000);

      // 4. Normals Estimation + Dip/HSV
      const normRes = await native.estimateNormalsAsync(subRand.cloud.id, {
        model: 'plane',
        useKnn: true,
        k: 12,
        orient: 'mst',
        convertToDipHsv: true,
      });
      expect(normRes.cloud.hasNormals).toBe(true);
      expect(normRes.cloud.scalarFieldNames).toContain('Dip (deg)');

      // 5. Multi-scale Geometric Features (all 17)
      const gf = await native.computeGeometricFeaturesAsync(
        subRand.cloud.id,
        Math.max(dna.recNormalRadius * 1.5, 0.5),
        (1 << 17) - 1
      );
      expect(gf.createdFields.length).toBe(17);
      expect(gf.cloud.scalarFieldNames).toContain('Planarity');
      expect(gf.cloud.scalarFieldNames).toContain('Verticality');

      // 6. Connected Components
      const cc = await native.extractConnectedComponentsAsync(subRand.cloud.id, {
        voxelSize: Math.max(dna.recCcVoxelSize * 2, 1.0),
        minPoints: 20,
        autoColor: true,
      });
      expect(cc.regionCount).toBeGreaterThanOrEqual(1);
      if (cc.labeledCloud) native.removeCloud(cc.labeledCloud.id);

      // 7. Smooth Surface Region Growing
      const rg = await native.regionGrowSmoothSurfacesAsync(subRand.cloud.id, {
        searchRadius: Math.max(dna.recNormalRadius * 2, 0.8),
        maxPlaneDist: 0.25,
        normalAngleDeg: 25,
        minPoints: 20,
      });
      expect(rg.regionCount).toBeGreaterThanOrEqual(1);
      if (rg.labeledCloud) native.removeCloud(rg.labeledCloud.id);

      // 8. Vectorized SF Calculator
      const sf = await native.evaluateSfExpressionAsync(subRand.cloud.id, 'normalize(sqrt(X^2 + Y^2))', 'NormRad');
      expect(sf.fieldName).toBe('NormRad');
      expect(sf.min).toBeCloseTo(0, 3);
      expect(sf.max).toBeCloseTo(1, 3);

      for (const c of sor.clouds) native.removeCloud(c.id);
      native.removeCloud(subSp.cloud.id);
      native.removeCloud(subRand.cloud.id);
    } finally {
      native.removeCloud(cid);
    }
  });

  it('supports Phase 6 triangle meshes, TargetID registration, ICP, C2C, Signed C2M, and M3C2', async () => {
    const native = loadNativeAddon();

    // 1. Triangle Mesh Engine + GPU Buffers + Sampling
    const mesh = await native.createDemoMesh('icosphere', 5.0, 3, 'UnitTestSphere');
    expect(mesh.triangleCount).toBe(1280);
    expect(mesh.surfaceArea).toBeGreaterThan(300);
    expect(mesh.signedVolume).toBeGreaterThan(500);

    const bufs = await native.getMeshBuffers(mesh.id);
    expect(bufs.vertices.length).toBe(mesh.vertexCount * 10);
    expect(bufs.indices.length).toBe(mesh.triangleCount * 3);

    const sampled = await native.samplePointsOnMeshAsync(mesh.id, 4000, 11);
    expect(sampled.cloud.pointCount).toBe(4000);

    // 2. Signed C2M on sampled points (should be ~0 distance on surface!)
    const c2m = await native.computeC2MDistanceAsync(mesh.id, sampled.cloud.id, {
      signedDistance: true,
    });
    expect(c2m.ok).toBe(true);
    expect(c2m.validCount).toBe(4000);
    expect(Math.abs(c2m.mean)).toBeLessThan(1e-3);

    // 3. Point-Pair Registration
    const align = native.alignPointPairs(
      [
        { label: 'A', refPt: [10, 0, 0], alignedPt: [0, 0, 0] },
        { label: 'B', refPt: [10, 5, 0], alignedPt: [0, 5, 0] },
        { label: 'C', refPt: [10, 0, 5], alignedPt: [0, 0, 5] },
      ],
      { adjustScale: false }
    );
    expect(align.ok).toBe(true);
    expect(align.rms).toBeLessThan(1e-9);
    expect(align.transform[3]).toBeCloseTo(10, 6);

    // 4. Real Lab 3 TargetID Auto-Match (sw1-pc.txt vs sw2-pc.txt)
    const labsDir = path.join(process.cwd(), 'CloudCompare_LabsForTest');
    const pc1 = path.join(labsDir, 'sw1-pc.txt');
    const pc2 = path.join(labsDir, 'sw2-pc.txt');
    if (fs.existsSync(pc1) && fs.existsSync(pc2)) {
      const l1 = await native.loadCloudAsync(pc1).promise;
      const l2 = await native.loadCloudAsync(pc2).promise;
      const tid = await native.alignByTargetLabelsAsync(l1.clouds[0].id, l2.clouds[0].id);
      expect(tid.ok).toBe(true);
      expect(tid.pairCount).toBe(5);
      expect(tid.rms).toBeLessThan(0.05);
      native.removeCloud(l1.clouds[0].id);
      native.removeCloud(l2.clouds[0].id);
    }

    // 5. Clone, shift, run C2C + M3C2 + ICP
    const shifted = await native.cloneCloud(sampled.cloud.id, 'ShiftedSphere');
    await native.applyTransformToCloud(
      shifted.id,
      [1, 0, 0, 0.2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      true
    );
    const c2c = await native.computeC2CDistanceAsync(sampled.cloud.id, shifted.id, {
      localModel: 'plane',
      splitXyz: true,
    });
    expect(c2c.ok).toBe(true);
    expect(c2c.scalarFieldsAdded).toContain('C2C_Distance');
    expect(c2c.scalarFieldsAdded).toContain('C2C_dX');

    const m3c2 = await native.computeM3C2DistanceAsync(sampled.cloud.id, shifted.id, {
      normalScale: 1.5,
      projScale: 1.2,
      maxDepth: 2.0,
      registrationError: 0.01,
    });
    expect(m3c2.ok).toBe(true);
    expect(m3c2.scalarFieldsAdded).toContain('M3C2_Distance');
    expect(m3c2.scalarFieldsAdded).toContain('M3C2_Uncertainty');

    const icp = await native.runIcpAsync(
      sampled.cloud.id,
      shifted.id,
      { mode: 'pointToPlane', maxIterations: 25, sampleLimit: 4000 },
      true
    );
    expect(icp.ok).toBe(true);
    expect(icp.finalRms).toBeLessThan(0.05);

    native.removeCloud(shifted.id);
    native.removeCloud(sampled.cloud.id);
    native.removeMesh(mesh.id);
  });
});
