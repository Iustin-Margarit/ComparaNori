import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';

describe('Phase 7 Native Addon v0.9.4 (E57/PCD/DXF/SHP, CSF, DEM/GeoTIFF, Volume, Delaunay, Poisson, RANSAC, Facets, Broom, Surfaces)', () => {
  const native = loadNativeAddon();
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-p7-ts-'));

  it('reports addonVersion 0.9.4', () => {
    const info = native.getSystemInfo();
    expect(info.addonVersion).toBe('0.9.4');
  });

  it('round-trips multi-scan E57 and PCD via N-API', async () => {
    const g1 = await native.generateSyntheticCloudAsync({ pointCount: 2000, seed: 1, includeRgb: true, includeIntensity: true }).promise;
    const g2 = await native.generateSyntheticCloudAsync({ pointCount: 1500, seed: 2, includeRgb: true }).promise;

    const e57Path = path.join(tmpDir, 'multi.e57');
    const saveE57 = await native.saveE57MultiAsync([g1.cloud.id, g2.cloud.id], e57Path);
    expect(saveE57.ok).toBe(true);

    const loadedE57 = await native.loadCloudAsync(e57Path).promise;
    expect(loadedE57.clouds.length).toBe(2);
    expect(loadedE57.clouds[0].pointCount).toBe(2000);
    expect(loadedE57.clouds[1].pointCount).toBe(1500);

    const pcdPath = path.join(tmpDir, 'cloud.pcd');
    const savePcd = await native.saveCloudAsync(g1.cloud.id, pcdPath, { binary: true });
    expect(savePcd.ok).toBe(true);
    const loadedPcd = await native.loadCloudAsync(pcdPath).promise;
    expect(loadedPcd.clouds.length).toBe(1);
    expect(loadedPcd.clouds[0].pointCount).toBe(2000);

    native.removeCloud(g1.cloud.id);
    native.removeCloud(g2.cloud.id);
    for (const c of [...loadedE57.clouds, ...loadedPcd.clouds]) native.removeCloud(c.id);
  });

  it('runs CSF, Rasterize/GeoTIFF/Contours (DXF & SHP), and 2.5D Volume via N-API', async () => {
    const syn = await native.generateSyntheticCloudAsync({ pointCount: 12_000, seed: 42, includeRgb: true }).promise;

    // 7.2 CSF
    const csf = await native.runCsfAsync(syn.cloud.id, {
      preset: 'relief',
      clothResolution: 1.5,
      classThreshold: 0.6,
      maxIterations: 120,
      generateClothMesh: true,
    });
    expect(csf.ok).toBe(true);
    expect(csf.groundCount + csf.offGroundCount).toBe(12_000);
    expect(csf.clothMesh?.triangleCount).toBeGreaterThan(20);

    // 7.3 Rasterize + Hillshade + GeoTIFF + DXF/SHP Contours
    const rast = await native.rasterizeCloudAsync(syn.cloud.id, {
      gridStep: 1.0,
      heightStat: 'mean',
      emptyFill: 'linear',
      generateHillshade: true,
      generateCloud: true,
      generateMesh: true,
      contourInterval: 1.0,
    });
    expect(rast.ok).toBe(true);
    expect(rast.validCells).toBeGreaterThan(10);
    expect(rast.hillshadeRgba).toBeInstanceOf(Uint8Array);
    expect(rast.rasterCloud?.pointCount).toBe(rast.validCells);
    expect(rast.rasterMesh?.triangleCount).toBeGreaterThan(10);

    const tifPath = path.join(tmpDir, 'dem.tif');
    const expTif = await native.exportGeoTiffAsync(rast.rasterId, tifPath, false);
    expect(expTif.ok).toBe(true);
    expect(fs.statSync(tifPath).size).toBeGreaterThan(100);

    const dxfPath = path.join(tmpDir, 'contours.dxf');
    const expDxf = await native.exportContoursAsync(rast.rasterId, 1.0, dxfPath);
    expect(expDxf.ok).toBe(true);
    expect(expDxf.contourCount).toBeGreaterThan(0);

    const vec = await native.loadVectorPolylinesAsync(dxfPath);
    expect(vec.ok).toBe(true);
    expect(vec.polylineCount).toBe(expDxf.contourCount);

    const shpPath = path.join(tmpDir, 'contours.shp');
    const expShp = await native.exportContoursAsync(rast.rasterId, 1.0, shpPath);
    expect(expShp.ok).toBe(true);
    const vecShp = await native.loadVectorPolylinesAsync(shpPath);
    expect(vecShp.ok).toBe(true);
    expect(vecShp.polylineCount).toBe(expShp.contourCount);

    // 7.4 Volume 2.5D
    const vol = await native.computeVolume2d5Async(null, syn.cloud.id, {
      gridStep: 1.0,
      useConstantPlane: true,
      constantPlaneZ: 0.0,
      generateDiffCloud: true,
    });
    expect(vol.ok).toBe(true);
    expect(vol.matchedArea).toBeGreaterThan(0);
    expect(vol.diffCloud?.pointCount).toBe(vol.validCells);

    native.removeCloud(syn.cloud.id);
    native.removeCloud(csf.groundCloud.id);
    native.removeCloud(csf.offGroundCloud.id);
    if (csf.clothMesh) native.removeMesh(csf.clothMesh.id);
    if (rast.rasterCloud) native.removeCloud(rast.rasterCloud.id);
    if (rast.rasterMesh) native.removeMesh(rast.rasterMesh.id);
    if (vol.diffCloud) native.removeCloud(vol.diffCloud.id);
  });

  it('runs 2.5D Delaunay, Screened Poisson, RANSAC, 3D Facets, Virtual Broom & Label Surfaces via N-API', async () => {
    const sphereMesh = await native.createDemoMesh('icosphere', 3.0, 3, 'ReconTestSphere');
    const sampled = await native.samplePointsOnMeshAsync(sphereMesh.id, 3000, 42);

    // 7.5 Screened Poisson
    const pois = await native.reconstructPoissonAsync(sampled.cloud.id, {
      octreeDepth: 5,
      pointWeight: 4.0,
    });
    expect(pois.ok).toBe(true);
    expect(pois.mesh.triangleCount).toBeGreaterThan(200);
    expect(pois.mesh.scalarFields).toContain('Poisson_Density');

    // 7.5 2.5D Delaunay on synthetic terrain subset
    const syn = await native.generateSyntheticCloudAsync({ pointCount: 3000, seed: 7 }).promise;
    const del = await native.reconstructDelaunayAsync(syn.cloud.id, { useBestFitPlane: false });
    expect(del.ok).toBe(true);
    expect(del.mesh.triangleCount).toBeGreaterThan(500);

    // 7.6 RANSAC
    const ransac = await native.detectRansacPrimitivesAsync(sampled.cloud.id, {
      detectPlanes: false,
      detectSpheres: true,
      detectCylinders: false,
      epsilon: 0.1,
      minSupportPoints: 500,
      spawnPrimitiveMeshes: true,
    });
    expect(ransac.ok).toBe(true);
    expect(ransac.primitives.length).toBeGreaterThanOrEqual(1);
    expect(ransac.primitives[0].type).toBe('sphere');

    // 7.7 Facets, Virtual Broom & Connected Surfaces
    const facets = await native.extractFacetsAsync(syn.cloud.id, {
      maxDistance: 0.2,
      maxAngleDeg: 20,
      minPoints: 40,
      generateMesh: true,
    });
    expect(facets.ok).toBe(true);
    expect(facets.facets.length).toBeGreaterThan(0);

    const broom = await native.runVirtualBroomAsync(syn.cloud.id, {
      broomWidth: 10,
      stepLength: 5,
      aboveThickness: 0.5,
      belowThickness: 0.5,
    });
    expect(broom.ok).toBe(true);
    expect(broom.cleanCount + broom.removedCount).toBe(3000);

    const surfs = await native.labelConnectedSurfacesAsync(sampled.cloud.id, {
      maxGap: 0.5,
      maxNormalAngleDeg: 35,
      minPoints: 50,
    });
    expect(surfs.ok).toBe(true);
    expect(surfs.surfaces.length).toBeGreaterThanOrEqual(1);

    // Cleanup
    native.removeMesh(sphereMesh.id);
    native.removeMesh(pois.mesh.id);
    native.removeMesh(del.mesh.id);
    for (const m of ransac.primitiveMeshes) native.removeMesh(m.id);
    if (facets.facetsMesh) native.removeMesh(facets.facetsMesh.id);
    native.removeCloud(sampled.cloud.id);
    native.removeCloud(syn.cloud.id);
    native.removeCloud(ransac.labeledCloud.id);
    native.removeCloud(facets.labeledCloud.id);
    native.removeCloud(broom.cleanCloud.id);
    native.removeCloud(broom.removedCloud.id);
    native.removeCloud(surfs.labeledCloud.id);
  });
});
