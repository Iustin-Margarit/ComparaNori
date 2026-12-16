import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Download,
  Layers,
  Map,
  Mountain,
  Play,
  Shapes,
  Sparkles,
} from 'lucide-react';
import type {
  CsfPreset,
  CsfResult,
  EmptyCellFillType,
  FacetsResult,
  LabelConnectedSurfacesResult,
  RansacResult,
  RasterStatType,
  RasterizeResult,
  VirtualBroomResult,
  Volume2d5Result,
} from '@shared/ipc';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useActiveCloudTarget } from '@ui/stores/activeTarget';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { useJobStore } from '@ui/stores/jobStore';
import { jobApi } from '../actions/jobApi';
import {
  detectRansacAction,
  reconstructDelaunayAction,
  reconstructPoissonAction,
  runCsfAction,
} from '@ui/actions/reconActions';
import { CollapsibleSection, WorkbenchHeader } from '@ui/components/ui';
import { operatorClouds } from './pairPicker';

type TabId = 'csf' | 'raster' | 'volume' | 'reconstruct' | 'analytics';

async function mountNativeCloud(
  cloudSummary: import('@shared/ipc').CloudSummary,
  parentId: string | null = null,
  transform?: readonly number[]
): Promise<string> {
  const oct = await window.cnori.buildOctree(cloudSummary.id);
  return useSceneStore.getState().addPointCloudEntity({
    name: cloudSummary.name,
    cloudId: cloudSummary.id,
    octreeMeta: oct.meta,
    cloudSummary,
    parentId,
    transform,
    recordUndo: true,
  });
}

export const GeoReconPanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);

  const tab = useUiPrefsStore((s) => s.gisTab);
  const setTab = useUiPrefsStore((s) => s.setGisTab);
  const [busy, setBusy] = useState(false);

  const cloudEntities = useMemo(() => operatorClouds(entities), [entities]);

  // 10.6 review #2: selection-only shared target (no silent fallback to hidden or unselected clouds).
  const target = useActiveCloudTarget();
  const activeCloud = target.canRun ? target.entity : null;

  // --- 7.2 CSF State ---
  const [csfPreset, setCsfPreset] = useState<CsfPreset>('relief');
  const [csfRes, setCsfRes] = useState(0.5);
  const [csfThresh, setCsfThresh] = useState(0.5);
  const [csfMaxIters, setCsfMaxIters] = useState(300);
  const [csfClothMesh, setCsfClothMesh] = useState(false); // 11.0: off like CloudCompare (it was an 8M-triangle mesh on Autzen)
  const [csfOut, setCsfOut] = useState<CsfResult | null>(null);

  // --- 7.3 Rasterize / DEM / GeoTIFF / Contours State ---
  const [rastStep, setRastStep] = useState(0.5);
  const [rastStat, setRastStat] = useState<RasterStatType>('mean');
  const [rastFill, setRastFill] = useState<EmptyCellFillType>('linear');
  const [rastGenCloud, setRastGenCloud] = useState(false);
  const [rastGenMesh, setRastGenMesh] = useState(false);
  const [contourInterval, setContourInterval] = useState(1.0);
  const [rastOut, setRastOut] = useState<RasterizeResult | null>(null);
  // H-07: the panel owns the native DEM raster behind `rastOut` (kept for GeoTIFF / contour export):
  // it is released when a new one replaces it and when the panel unmounts.
  const ownedRasterRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);
  useEffect(() => {
    unmountedRef.current = false;
    // After an engine restart the id names a raster of the dead process (and may be reused): drop it.
    const offEngine = window.cnori.onEngineEvent(() => {
      ownedRasterRef.current = null;
      setRastOut(null);
    });
    return () => {
      offEngine();
      unmountedRef.current = true;
      if (ownedRasterRef.current !== null) void window.cnori.removeRaster(ownedRasterRef.current);
      ownedRasterRef.current = null;
    };
  }, []);
  const adoptRaster = (res: RasterizeResult) => {
    if (unmountedRef.current) {
      void window.cnori.removeRaster(res.rasterId); // finished after the panel closed
      return;
    }
    const prev = ownedRasterRef.current;
    ownedRasterRef.current = res.rasterId;
    setRastOut(res);
    if (prev !== null && prev !== res.rasterId) void window.cnori.removeRaster(prev);
  };
  const hillshadeCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- 7.4 Volume 2.5D State ---
  const [volGroundEid, setVolGroundEid] = useState<string>('');
  const [volCeilEid, setVolCeilEid] = useState<string>('');
  const [volUsePlane, setVolUsePlane] = useState(false);
  const [volPlaneZ, setVolPlaneZ] = useState(0.0);
  const [volStep, setVolStep] = useState(0.5);
  const [volEmptyFill, setVolEmptyFill] = useState<EmptyCellFillType>('leaveEmpty');
  const [volGenDiffCloud, setVolGenDiffCloud] = useState(true);
  const [volGenDiffMesh, setVolGenDiffMesh] = useState(false);
  const [volOut, setVolOut] = useState<Volume2d5Result | null>(null);

  // --- 7.5 Reconstruction State ---
  const [delBestFit, setDelBestFit] = useState(false);
  const [delMaxEdge, setDelMaxEdge] = useState(0.0);
  const [poisDepth, setPoisDepth] = useState(6);
  const [poisWeight, setPoisWeight] = useState(4.0);
  const [poisTrimQ, setPoisTrimQ] = useState(0.0);

  // --- 7.6 RANSAC & 7.7 Facets / Broom / Surfaces State ---
  const [rPlanes, setRPlanes] = useState(true);
  const [rSpheres, setRSpheres] = useState(true);
  const [rCylinders, setRCylinders] = useState(true);
  const [rCones, setRCones] = useState(false);
  const [rTori, setRTori] = useState(false);
  const [rEps, setREps] = useState(0.05);
  const [rBitEps, setRBitEps] = useState(0.25);
  const [rNormDeg, setRNormDeg] = useState(25);
  const [rMinSup, setRMinSup] = useState(300);
  const [rSpawnMeshes, setRSpawnMeshes] = useState(true);
  const [rSplitSubs, setRSplitSubs] = useState(false);
  const [ransacOut, setRansacOut] = useState<RansacResult | null>(null);

  const [facetDist, setFacetDist] = useState(0.05);
  const [facetAngle, setFacetAngle] = useState(20);
  const [facetMinPts, setFacetMinPts] = useState(50);
  const [facetsOut, setFacetsOut] = useState<FacetsResult | null>(null);

  const [broomWidth, setBroomWidth] = useState(5.0);
  const [broomStep, setBroomStep] = useState(2.0);
  const [broomThick, setBroomThick] = useState(0.15);
  const [broomOut, setBroomOut] = useState<VirtualBroomResult | null>(null);

  const [surfGap, setSurfGap] = useState(0.25);
  const [surfAngle, setSurfAngle] = useState(25);
  const [surfMinPts, setSurfMinPts] = useState(50);
  const [surfOut, setSurfOut] = useState<LabelConnectedSurfacesResult | null>(null);

  // 11.0 review U-10.7: a CSF ground cloud ("*_Ground") is the natural "before" surface, so it is
  // pre-selected there, and the ceiling defaults to the first other cloud.
  const groundGuess = cloudEntities.find((c) => /_ground$/i.test(c.name))?.id;
  const effVolGround = volGroundEid || groundGuess || cloudEntities[0]?.id || '';
  const effVolCeil =
    volCeilEid || cloudEntities.find((c) => c.id !== effVolGround)?.id || cloudEntities[0]?.id || '';

  // Paint live Horn hillshade preview on canvas whenever rastOut updates
  useEffect(() => {
    const canvas = hillshadeCanvasRef.current;
    if (!canvas || !rastOut?.hillshadeRgba || rastOut.width <= 0 || rastOut.height <= 0) return;
    canvas.width = rastOut.width;
    canvas.height = rastOut.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const rgba = new Uint8ClampedArray(rastOut.hillshadeRgba);
    const img = new ImageData(rgba, rastOut.width, rastOut.height);
    ctx.putImageData(img, 0, 0);
  }, [rastOut]);

  const handleRunCsf = async () => {
    if (!activeCloud?.cloudId) return;
    setBusy(true);
    try {
      const res = await runCsfAction(activeCloud.id, {
        preset: csfPreset,
        clothResolution: csfRes,
        classThreshold: csfThresh,
        maxIterations: csfMaxIters,
        generateClothMesh: csfClothMesh,
      });
      if (res) setCsfOut(res);
    } finally {
      setBusy(false);
    }
  };

  const handleRasterize = async () => {
    if (!activeCloud?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('2.5D Rasterize / DEM', 'Projecting grid, filling gaps & hillshading...');
    setBusy(true);
    try {
      const res = await jobApi(jid).rasterizeCloud(activeCloud.cloudId, {
        gridStep: rastStep,
        projectionAxis: 2,
        heightStat: rastStat,
        emptyFill: rastFill,
        generateCloud: rastGenCloud,
        generateMesh: rastGenMesh,
        generateHillshade: true,
        contourInterval: contourInterval > 0 ? contourInterval : 0,
      });
      adoptRaster(res);
      if (res.rasterCloud) await mountNativeCloud(res.rasterCloud, activeCloud.parentId, activeCloud.transform);
      if (res.rasterMesh) {
        scene.addMeshEntity({ name: res.rasterMesh.name, meshSummary: res.rasterMesh, parentId: activeCloud.parentId, transform: activeCloud.transform });
      }
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `DEM Raster ${res.width}x${res.height} (step=${res.gridStep} m, Z=[${res.minHeight.toFixed(2)}, ${res.maxHeight.toFixed(2)}], ${res.contourCount} contours) in ${res.elapsedMs.toFixed(1)} ms`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `Rasterize failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleExportGeoTiff = async (hillshadeRgb: boolean) => {
    if (!rastOut) return;
    const scene = useSceneStore.getState();
    const outPath = await window.cnori.saveGisDialog(
      `${activeCloud?.name ?? 'dem'}${hillshadeRgb ? '_hillshade' : '_dem'}.tif`,
      'geotiff'
    );
    if (!outPath) return;
    try {
      const res = await window.cnori.exportGeoTiff(rastOut.rasterId, outPath, hillshadeRgb);
      scene.log('ok', `Exported GeoTIFF (${hillshadeRgb ? 'RGB Hillshade' : 'Float32 DEM'}) -> ${outPath} (${res.elapsedMs.toFixed(1)} ms)`);
    } catch (err) {
      scene.log('error', `GeoTIFF export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleExportContours = async () => {
    if (!rastOut) return;
    const scene = useSceneStore.getState();
    const outPath = await window.cnori.saveGisDialog(`${activeCloud?.name ?? 'dem'}_contours.dxf`, 'contours');
    if (!outPath) return;
    try {
      const res = await window.cnori.exportContours(rastOut.rasterId, Math.max(contourInterval, 0.05), outPath);
      scene.log('ok', `Exported ${res.contourCount} Marching Squares contours -> ${outPath} (${res.elapsedMs.toFixed(1)} ms)`);
    } catch (err) {
      scene.log('error', `Contour export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleComputeVolume = async () => {
    const ceilEnt = entities[effVolCeil];
    const groundEnt = volUsePlane ? null : entities[effVolGround];
    if (!ceilEnt?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('2.5D Volume Cut/Fill', 'Rasterizing surfaces & integrating volume...');
    setBusy(true);
    try {
      const res = await jobApi(jid).computeVolume2d5(
        groundEnt?.cloudId ?? null,
        ceilEnt.cloudId,
        {
          gridStep: volStep,
          emptyFill: volEmptyFill,
          useConstantPlane: volUsePlane,
          constantPlaneZ: volPlaneZ,
          generateDiffCloud: volGenDiffCloud,
          generateDiffMesh: volGenDiffMesh,
        }
      );
      void window.cnori.removeRaster(res.rasterId); // H-07: the difference grid is not used after this
      setVolOut(res);
      if (res.diffCloud) await mountNativeCloud(res.diffCloud);
      if (res.diffMesh) scene.addMeshEntity({ name: res.diffMesh.name, meshSummary: res.diffMesh });
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `2.5D Volume: Fill=+${res.fillVolume.toFixed(2)} m³, Cut=-${res.cutVolume.toFixed(2)} m³, Net=${res.netVolume.toFixed(2)} m³ (Area=${res.matchedArea.toFixed(1)} m²) in ${res.elapsedMs.toFixed(1)} ms`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `Volume 2.5D failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleDelaunay = async () => {
    if (!activeCloud?.cloudId) return;
    setBusy(true);
    try {
      await reconstructDelaunayAction(activeCloud.id, { useBestFitPlane: delBestFit, maxEdgeLength: delMaxEdge });
    } finally {
      setBusy(false);
    }
  };

  const handlePoisson = async () => {
    if (!activeCloud?.cloudId) return;
    setBusy(true);
    try {
      await reconstructPoissonAction(activeCloud.id, {
        octreeDepth: poisDepth,
        pointWeight: poisWeight,
        densityTrimQuantile: poisTrimQ,
        autoEstimateNormals: true,
      });
    } finally {
      setBusy(false);
    }
  };

  const handleRansac = async () => {
    if (!activeCloud?.cloudId) return;
    setBusy(true);
    try {
      const res = await detectRansacAction(activeCloud.id, {
        detectPlanes: rPlanes,
        detectSpheres: rSpheres,
        detectCylinders: rCylinders,
        detectCones: rCones,
        detectTori: rTori,
        epsilon: rEps,
        bitmapEpsilon: rBitEps,
        normalThresholdDeg: rNormDeg,
        minSupportPoints: rMinSup,
        spawnPrimitiveMeshes: rSpawnMeshes,
        splitPointSubsets: rSplitSubs,
      });
      if (res) setRansacOut(res);
    } finally {
      setBusy(false);
    }
  };

  const handleFacets = async () => {
    if (!activeCloud?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('3D Facets (Dip / Dip-Dir)', 'Subdividing & merging coplanar facets...');
    setBusy(true);
    try {
      const res = await jobApi(jid).extractFacets(activeCloud.cloudId, {
        maxDistance: facetDist,
        maxAngleDeg: facetAngle,
        minPoints: facetMinPts,
        generateMesh: true,
      });
      setFacetsOut(res);
      await mountNativeCloud(res.labeledCloud, activeCloud.parentId, activeCloud.transform);
      if (res.facetsMesh) {
        scene.addMeshEntity({ name: res.facetsMesh.name, meshSummary: res.facetsMesh, parentId: activeCloud.parentId, transform: activeCloud.transform });
      }
      jobs.finishJob(jid, res.elapsedMs);
      scene.log('ok', `Extracted ${res.facets.length} 3D facets in ${res.elapsedMs.toFixed(1)} ms`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `3D Facets failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleVirtualBroom = async () => {
    if (!activeCloud?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('Virtual Broom', 'Sweeping surface corridor & separating clutter...');
    setBusy(true);
    try {
      const res = await jobApi(jid).runVirtualBroom(activeCloud.cloudId, {
        broomWidth,
        stepLength: broomStep,
        aboveThickness: broomThick,
        belowThickness: broomThick,
      });
      setBroomOut(res);
      await mountNativeCloud(res.cleanCloud, activeCloud.parentId, activeCloud.transform);
      if (res.removedCount > 0) await mountNativeCloud(res.removedCloud, activeCloud.parentId, activeCloud.transform);
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `Virtual Broom (${res.windowsSwept} windows): ${res.cleanCount.toLocaleString()} clean / ${res.removedCount.toLocaleString()} clutter in ${res.elapsedMs.toFixed(1)} ms`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `Virtual Broom failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleLabelSurfaces = async () => {
    if (!activeCloud?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('Label Connected Surfaces', 'Growing normal-consistent surfaces...');
    setBusy(true);
    try {
      const res = await jobApi(jid).labelConnectedSurfaces(activeCloud.cloudId, {
        maxGap: surfGap,
        maxNormalAngleDeg: surfAngle,
        minPoints: surfMinPts,
        autoColor: true,
        splitClouds: false,
      });
      setSurfOut(res);
      await mountNativeCloud(res.labeledCloud, activeCloud.parentId, activeCloud.transform);
      jobs.finishJob(jid, res.elapsedMs);
      scene.log('ok', `Labeled ${res.surfaces.length} connected surfaces (${res.assignedPoints.toLocaleString()} pts) in ${res.elapsedMs.toFixed(1)} ms`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `Label Connected Surfaces failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleExportCloudFormat = async () => {
    if (!activeCloud?.cloudId) return;
    const scene = useSceneStore.getState();
    const outPath = await window.cnori.saveGisDialog(`${activeCloud.name}.e57`, 'cloud');
    if (!outPath) return;
    try {
      const res = await window.cnori.saveCloudFile(activeCloud.cloudId, outPath, true);
      scene.log('ok', `Exported ${activeCloud.name} -> ${outPath} (${res.elapsedMs.toFixed(1)} ms)`);
    } catch (err) {
      scene.log('error', `Cloud export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="panel-body inspector-scroll">
      <WorkbenchHeader
        targetKind="pointcloud"
        targetName={target.entity?.name}
        targetEntityId={target.entity?.id}
        status={target.status}
        targetMeta={
          target.entity?.octreeMeta
            ? `${(target.entity.octreeMeta.totalPoints / 1e6).toFixed(2)}M pts`
            : undefined
        }
        rightAction={
          activeCloud ? (
            <button
              type="button"
              className="btn-compact"
              onClick={() => void handleExportCloudFormat()}
              title="Export as E57, PCD, PLY, LAS/LAZ, XYZ"
            >
              <Download size={12} />
              <span>Export…</span>
            </button>
          ) : undefined
        }
      />

      <div className="tool-tab-bar" style={{ flexWrap: 'wrap' }}>
        {([
          ['csf', 'CSF Ground', <Mountain size={12} key="csf" />],
          ['raster', 'DEM / GIS', <Map size={12} key="raster" />],
          ['volume', '2.5D Vol', <Layers size={12} key="vol" />],
          ['reconstruct', 'Surface', <Box size={12} key="rec" />],
          ['analytics', 'Shapes / Broom', <Shapes size={12} key="ana" />],
        ] as [TabId, string, React.ReactNode][]).map(([id, label, icon]) => (
          <button
            key={id}
            type="button"
            className={`tool-tab ${tab === id ? 'active' : ''}`}
            onClick={() => setTab(id)}
          >
            {icon}
            <span>{label}</span>
          </button>
        ))}
      </div>

      {/* 7.2 CSF TAB */}
      {tab === 'csf' && (
        <div className="section-card">
          <div className="section-title">Cloth Simulation Filter (Ground / Off-Ground)</div>
          <label className="field-row">
            <span>Scene Preset</span>
            <select value={csfPreset} onChange={(e) => setCsfPreset(e.target.value as CsfPreset)}>
              <option value="steepSlope">Steep Slope (Rigidness 1)</option>
              <option value="relief">Relief / Hills (Rigidness 2)</option>
              <option value="flat">Flat Terrain (Rigidness 3)</option>
            </select>
          </label>
          <label className="field-row">
            <span>Cloth Resolution (m)</span>
            <input type="number" step="0.1" min="0.05" value={csfRes} onChange={(e) => setCsfRes(Number(e.target.value))} />
          </label>
          <label className="field-row">
            <span>Class Threshold (m)</span>
            <input type="number" step="0.05" min="0.02" value={csfThresh} onChange={(e) => setCsfThresh(Number(e.target.value))} />
          </label>
          <CollapsibleSection title="Advanced Options" defaultOpen={false}>
            <label className="field-row">
              <span>Max Iterations</span>
              <input type="number" step="50" min="50" max="1500" value={csfMaxIters} onChange={(e) => setCsfMaxIters(Number(e.target.value))} />
            </label>
            <label className="field-check">
              <input type="checkbox" checked={csfClothMesh} onChange={(e) => setCsfClothMesh(e.target.checked)} />
              <span>Spawn Simulated Cloth Mesh</span>
            </label>
          </CollapsibleSection>
          <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handleRunCsf()}>
            <Mountain size={13} />
            <span>{busy ? 'Simulating…' : 'Run CSF Ground Classification'}</span>
          </button>
          {csfOut && (
            <div className="stat-box" style={{ marginTop: 8, fontSize: 11 }}>
              <div>Ground (Class 2): <strong>{csfOut.groundCount.toLocaleString()}</strong> pts</div>
              <div>Off-Ground (Class 1): <strong>{csfOut.offGroundCount.toLocaleString()}</strong> pts</div>
              <div>Cloth Grid: {csfOut.clothCols}×{csfOut.clothRows} ({csfOut.iterationsRun} iters, {csfOut.elapsedMs.toFixed(1)} ms)</div>
            </div>
          )}
        </div>
      )}

      {/* 7.3 RASTERIZE / DEM / GEOTIFF / CONTOURS TAB */}
      {tab === 'raster' && (
        <div className="section-card">
          <div className="section-title">2.5D Rasterize / DEM / Hillshade / Contours</div>
          <label className="field-row">
            <span>Grid Step (m)</span>
            <input type="number" step="0.1" min="0.05" value={rastStep} onChange={(e) => setRastStep(Number(e.target.value))} />
          </label>
          <label className="field-row">
            <span>Cell Statistic</span>
            <select value={rastStat} onChange={(e) => setRastStat(e.target.value as RasterStatType)}>
              <option value="mean">Mean Height</option>
              <option value="min">Minimum (DTM)</option>
              <option value="max">Maximum (DSM)</option>
              <option value="median">Median Height</option>
              <option value="stdDev">Height StdDev</option>
            </select>
          </label>
          <label className="field-row">
            <span>Contour Interval (m)</span>
            <input type="number" step="0.25" min="0" value={contourInterval} onChange={(e) => setContourInterval(Number(e.target.value))} />
          </label>
          <CollapsibleSection title="Advanced Options" defaultOpen={false}>
            <label className="field-row">
              <span>Empty Cell Fill</span>
              <select value={rastFill} onChange={(e) => setRastFill(e.target.value as EmptyCellFillType)}>
                <option value="linear">Linear / Laplace Fill</option>
                <option value="kriging">Kriging / IDW Fill</option>
                <option value="leaveEmpty">Leave Empty (NoData)</option>
                <option value="minHeight">Min Height</option>
                <option value="maxHeight">Max Height</option>
              </select>
            </label>
            <div style={{ display: 'flex', gap: 10 }}>
              <label className="field-check">
                <input type="checkbox" checked={rastGenCloud} onChange={(e) => setRastGenCloud(e.target.checked)} />
                <span>DEM Cloud</span>
              </label>
              <label className="field-check">
                <input type="checkbox" checked={rastGenMesh} onChange={(e) => setRastGenMesh(e.target.checked)} />
                <span>DEM Mesh</span>
              </label>
            </div>
          </CollapsibleSection>
          <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handleRasterize()}>
            <Map size={13} />
            <span>{busy ? 'Rasterizing…' : 'Generate DEM & Hillshade'}</span>
          </button>

          {rastOut && (
            <div style={{ marginTop: 8 }}>
              <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 4 }}>
                Grid {rastOut.width}×{rastOut.height} · Z [{rastOut.minHeight.toFixed(2)}, {rastOut.maxHeight.toFixed(2)}] m · {rastOut.contourCount} contours
              </div>
              <canvas
                ref={hillshadeCanvasRef}
                style={{ width: '100%', maxHeight: 160, objectFit: 'contain', background: 'var(--chart-bg)', borderRadius: 6, border: '1px solid var(--border)' }}
              />
              <div style={{ display: 'flex', gap: 4, marginTop: 6, flexWrap: 'wrap' }}>
                <button className="btn-compact" onClick={() => void handleExportGeoTiff(false)}><Download size={11} /><span>GeoTIFF (Float32)</span></button>
                <button className="btn-compact" onClick={() => void handleExportGeoTiff(true)}><Download size={11} /><span>Hillshade TIFF</span></button>
                <button className="btn-compact" onClick={() => void handleExportContours()}><Download size={11} /><span>Contours DXF/SHP/CSV</span></button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 7.4 2.5D VOLUME TAB */}
      {tab === 'volume' && (
        <div className="section-card">
          <div className="section-title">2.5D Cut / Fill / Net Volume</div>
          <label className="field-check">
            <input type="checkbox" checked={volUsePlane} onChange={(e) => setVolUsePlane(e.target.checked)} />
            <span>Compare vs Constant Elevation Plane</span>
          </label>
          {volUsePlane ? (
            <label className="field-row">
              <span>Ref Plane Z (m)</span>
              <input type="number" step="0.5" value={volPlaneZ} onChange={(e) => setVolPlaneZ(Number(e.target.value))} />
            </label>
          ) : (
            <label className="field-row">
              <span>Ground (Before)</span>
              <select value={effVolGround} onChange={(e) => setVolGroundEid(e.target.value)}>
                {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </label>
          )}
          <label className="field-row">
            <span>Ceil (After)</span>
            <select value={effVolCeil} onChange={(e) => setVolCeilEid(e.target.value)}>
              {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </label>
          <label className="field-row">
            <span>Grid Step (m)</span>
            <input type="number" step="0.1" min="0.05" value={volStep} onChange={(e) => setVolStep(Number(e.target.value))} />
          </label>
          <label className="field-row">
            <span>Empty Cell Fill</span>
            <select value={volEmptyFill} onChange={(e) => setVolEmptyFill(e.target.value as EmptyCellFillType)}>
              <option value="leaveEmpty">Leave Empty (NoData)</option>
              <option value="linear">Linear / Laplace (Inside Hull)</option>
              <option value="kriging">Kriging / IDW (Inside Hull)</option>
            </select>
          </label>
          <div style={{ display: 'flex', gap: 10 }}>
            <label className="field-check">
              <input type="checkbox" checked={volGenDiffCloud} onChange={(e) => setVolGenDiffCloud(e.target.checked)} />
              <span>Diff Cloud</span>
            </label>
            <label className="field-check">
              <input type="checkbox" checked={volGenDiffMesh} onChange={(e) => setVolGenDiffMesh(e.target.checked)} />
              <span>Diff Mesh</span>
            </label>
          </div>
          <button className="btn-primary" disabled={busy || cloudEntities.length === 0} onClick={() => void handleComputeVolume()}>
            <Layers size={13} />
            <span>{busy ? 'Computing…' : 'Compute 2.5D Volume'}</span>
          </button>

          {volOut && (
            <div className="stat-box" style={{ marginTop: 8, fontSize: 11 }}>
              <div style={{ color: 'var(--danger)' }}>Added (Fill): <strong>+{volOut.fillVolume.toFixed(3)} m³</strong></div>
              <div style={{ color: 'var(--accent)' }}>Removed (Cut): <strong>-{volOut.cutVolume.toFixed(3)} m³</strong></div>
              <div style={{ color: 'var(--ok)' }}>Net Volume: <strong>{volOut.netVolume.toFixed(3)} m³</strong></div>
              <div>Matched Area: {volOut.matchedArea.toFixed(2)} m² ({volOut.validCells} cells)</div>
              <button
                className="btn-compact"
                style={{ marginTop: 4 }}
                onClick={() => void window.cnori.saveTextFile('volume_report.txt', 'txt', volOut.report)}
              >
                <Download size={11} />
                <span>Export Report (.txt)</span>
              </button>
            </div>
          )}
        </div>
      )}

      {/* 7.5 SURFACE RECONSTRUCTION TAB */}
      {tab === 'reconstruct' && (
        <>
          <div className="section-card">
            <div className="section-title">2.5D Delaunay Triangulation</div>
            <label className="field-check">
              <input type="checkbox" checked={delBestFit} onChange={(e) => setDelBestFit(e.target.checked)} />
              <span>Project onto PCA Best-Fit Plane (else XY)</span>
            </label>
            <label className="field-row">
              <span title="Longest triangle edge kept, in metres (0 = no limit)">Max Edge m (0 = off)</span>
              <input type="number" step="0.25" min="0" value={delMaxEdge} onChange={(e) => setDelMaxEdge(Number(e.target.value))} />
            </label>
            <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handleDelaunay()}>
              <Box size={13} />
              <span>Build 2.5D Delaunay Mesh</span>
            </button>
          </div>

          <div className="section-card" style={{ marginTop: 8 }}>
            <div className="section-title">Screened Poisson Surface Reconstruction</div>
            <label className="field-row">
              <span>Octree Depth (4–8)</span>
              <input type="number" min="4" max="8" value={poisDepth} onChange={(e) => setPoisDepth(Number(e.target.value))} />
            </label>
            <CollapsibleSection title="Advanced Options" defaultOpen={false}>
              <label className="field-row">
                <span>Screening Weight (α)</span>
                <input type="number" step="0.5" min="0" value={poisWeight} onChange={(e) => setPoisWeight(Number(e.target.value))} />
              </label>
              <label className="field-row">
                <span>Density Trim Quantile (0..0.5)</span>
                <input type="number" step="0.02" min="0" max="0.5" value={poisTrimQ} onChange={(e) => setPoisTrimQ(Number(e.target.value))} />
              </label>
            </CollapsibleSection>
            <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handlePoisson()}>
              <Sparkles size={13} />
              <span>Run Screened Poisson Reconstruction</span>
            </button>
          </div>
        </>
      )}

      {/* 7.6 RANSAC & 7.7 FACETS / BROOM / SURFACES TAB */}
      {tab === 'analytics' && (
        <>
          <div className="section-card">
            <div className="section-title">RANSAC Primitive Shape Detection</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 4 }}>
              <label className="field-check"><input type="checkbox" checked={rPlanes} onChange={(e) => setRPlanes(e.target.checked)} /><span>Planes</span></label>
              <label className="field-check"><input type="checkbox" checked={rSpheres} onChange={(e) => setRSpheres(e.target.checked)} /><span>Spheres</span></label>
              <label className="field-check"><input type="checkbox" checked={rCylinders} onChange={(e) => setRCylinders(e.target.checked)} /><span>Cylinders</span></label>
              <label className="field-check"><input type="checkbox" checked={rCones} onChange={(e) => setRCones(e.target.checked)} /><span>Cones</span></label>
              <label className="field-check"><input type="checkbox" checked={rTori} onChange={(e) => setRTori(e.target.checked)} /><span>Tori</span></label>
            </div>
            <label className="field-row"><span>Distance ε (m)</span><input type="number" step="0.01" min="0.002" value={rEps} onChange={(e) => setREps(Number(e.target.value))} /></label>
            <CollapsibleSection title="Advanced Options" defaultOpen={false}>
              <label className="field-row"><span>Bitmap Res (m)</span><input type="number" step="0.05" min="0" value={rBitEps} onChange={(e) => setRBitEps(Number(e.target.value))} /></label>
              <label className="field-row"><span>Normal Tol (°)</span><input type="number" step="5" min="2" max="85" value={rNormDeg} onChange={(e) => setRNormDeg(Number(e.target.value))} /></label>
              <label className="field-row"><span>Min Support Pts</span><input type="number" step="50" min="20" value={rMinSup} onChange={(e) => setRMinSup(Number(e.target.value))} /></label>
              <div style={{ display: 'flex', gap: 8 }}>
                <label className="field-check"><input type="checkbox" checked={rSpawnMeshes} onChange={(e) => setRSpawnMeshes(e.target.checked)} /><span>Spawn Meshes</span></label>
                <label className="field-check"><input type="checkbox" checked={rSplitSubs} onChange={(e) => setRSplitSubs(e.target.checked)} /><span>Split Subsets</span></label>
              </div>
            </CollapsibleSection>
            <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handleRansac()}>
              <Shapes size={13} />
              <span>Detect RANSAC Primitives</span>
            </button>
            {ransacOut && (
              <div className="stat-box" style={{ marginTop: 6, fontSize: 11, maxHeight: 110, overflowY: 'auto' }}>
                {ransacOut.primitives.map((p, i) => (
                  // 11.0 review U-07: long lines wrap instead of being cut off.
                  <div key={i} style={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}>
                    <strong>{p.name}</strong>: {p.inlierCount.toLocaleString()} pts, RMS={p.rmsError.toFixed(4)}m
                    {p.radius > 0 ? `, R=${p.radius.toFixed(3)}m` : ''}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="section-card" style={{ marginTop: 8 }}>
            <div className="section-title">3D Facets (Dip / Dip-Direction)</div>
            <label className="field-row"><span>Max RMS Dist (m)</span><input type="number" step="0.01" min="0.005" value={facetDist} onChange={(e) => setFacetDist(Number(e.target.value))} /></label>
            <label className="field-row"><span>Max Merge Angle (°)</span><input type="number" step="2" min="2" max="60" value={facetAngle} onChange={(e) => setFacetAngle(Number(e.target.value))} /></label>
            <label className="field-row"><span>Min Points / Facet</span><input type="number" step="10" min="10" value={facetMinPts} onChange={(e) => setFacetMinPts(Number(e.target.value))} /></label>
            <button className="btn-primary" disabled={busy || !activeCloud} onClick={() => void handleFacets()}>
              <Play size={13} />
              <span>Extract 3D Facets</span>
            </button>
            {facetsOut && (
              <div className="stat-box" style={{ marginTop: 6, fontSize: 11 }}>
                <div>Extracted <strong>{facetsOut.facets.length}</strong> facets ({facetsOut.elapsedMs.toFixed(1)} ms)</div>
                <button
                  className="btn-compact"
                  style={{ marginTop: 4 }}
                  onClick={() => void window.cnori.saveTextFile('facets_stereonet.csv', 'csv', facetsOut.csvReport)}
                >
                  <Download size={11} />
                  <span>Export Stereonet CSV</span>
                </button>
              </div>
            )}
          </div>

          <div className="section-card" style={{ marginTop: 8 }}>
            <div className="section-title">Virtual Broom & Connected Surfaces</div>
            <label className="field-row"><span>Broom Width / Step (m)</span>
              <div style={{ display: 'flex', gap: 4 }}>
                <input type="number" step="0.5" value={broomWidth} onChange={(e) => setBroomWidth(Number(e.target.value))} style={{ width: 58 }} />
                <input type="number" step="0.5" value={broomStep} onChange={(e) => setBroomStep(Number(e.target.value))} style={{ width: 58 }} />
              </div>
            </label>
            <label className="field-row"><span>Broom Thickness ±(m)</span><input type="number" step="0.05" value={broomThick} onChange={(e) => setBroomThick(Number(e.target.value))} /></label>
            <button className="btn-compact" disabled={busy || !activeCloud} onClick={() => void handleVirtualBroom()}>
              Run Virtual Broom Sweep
            </button>
            {broomOut && <div style={{ fontSize: 11, marginTop: 3 }}>Clean: {broomOut.cleanCount.toLocaleString()} • Clutter: {broomOut.removedCount.toLocaleString()}</div>}

            <hr style={{ border: 'none', borderTop: '1px solid var(--border-subtle)', margin: '8px 0' }} />
            <label className="field-row"><span>Surface Max Gap (m)</span><input type="number" step="0.05" value={surfGap} onChange={(e) => setSurfGap(Number(e.target.value))} /></label>
            <label className="field-row"><span>Normal Angle (°)</span><input type="number" step="5" value={surfAngle} onChange={(e) => setSurfAngle(Number(e.target.value))} /></label>
            <label className="field-row"><span>Min Pts / Surface</span><input type="number" step="10" value={surfMinPts} onChange={(e) => setSurfMinPts(Number(e.target.value))} /></label>
            <button className="btn-compact" disabled={busy || !activeCloud} onClick={() => void handleLabelSurfaces()}>
              Label Connected Surfaces
            </button>
            {surfOut && <div style={{ fontSize: 11, marginTop: 3 }}>Labeled {surfOut.surfaces.length} surfaces ({surfOut.assignedPoints.toLocaleString()} pts)</div>}
          </div>
        </>
      )}
    </div>
  );
};
