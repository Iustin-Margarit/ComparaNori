import React, { useCallback, useEffect, useRef } from 'react';
import { installDescribeTip } from './actions/assistantActions';
import {
  DockviewReact,
  type DockviewApi,
  type DockviewReadyEvent,
  type IDockviewPanelProps,
} from 'dockview';
import 'dockview/dist/styles/dockview.css';

import { useSceneStore, buildTrsMatrix4 } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import {
  isLightTheme,
  LAYOUT_STORAGE_KEY,
  useUiPrefsStore,
  type WorkbenchId,
} from '@ui/stores/uiPrefsStore';
import { offerTutorial } from '@ui/stores/tutorialStore';
import { installFeedback } from '@ui/feedback';
import { installTaskbarProgress } from '@ui/taskbarProgress';
import { runGpuBench } from '@ui/gpuBench';
import { runStressBench } from '@ui/stressBench';
import { runSecurityProbe } from '@ui/securityProbe';
import { configureJobBridge, useJobStore } from '@ui/stores/jobStore';
import { computeClipBoxParams } from '@engine/tools/interactiveMath';
import {
  generateSyntheticAction,
  getViewportEngine,
  openFilesAction,
  requestViewportRemount,
  getViewportReadyEpochMs,
} from '@ui/actions/workspaceActions';
import { engineRestartedNote } from '@ui/actions/lostItemActions';
import { saveProjectAction, trackAnnotationEdits } from '@ui/actions/projectActions';
import { handleAppKeyDown } from '@ui/shortcuts';
import {
  applyLeftColumnConstraints,
  DEFAULT_LEFT_SIDEBAR_WIDTH,
  handleDockContainerLayout,
  handleDockPanelRemoved,
  refreshDockVisibility,
  registerDockApi,
  selectWorkbench,
  setPinnedLeftSidebarWidth,
  syncPinnedLeftWidthFromLayout,
} from '@ui/dockApi';
import { ViewportPanel } from '@ui/components/ViewportPanel';
import { SceneTreePanel } from '@ui/components/SceneTreePanel';
import { InspectorPanel } from '@ui/components/InspectorPanel';
import { ScalarHistogramPanel } from '@ui/components/ScalarHistogramPanel';
import { ToolsPanel } from '@ui/components/ToolsPanel';
import { ProcessingPanel } from '@ui/components/ProcessingPanel';
import { RegistrationComparePanel } from '@ui/components/RegistrationComparePanel';
import { GeoReconPanel } from '@ui/components/GeoReconPanel';
import { TransformModal } from '@ui/components/TransformModal';
import { ConsolePanel } from '@ui/components/ConsolePanel';
import { CommandPalette } from '@ui/components/CommandPalette';
import { SettingsModal } from '@ui/components/SettingsModal';
import { HelpModal } from '@ui/components/HelpModal';
import { TitleBar } from '@ui/components/TitleBar';
import { MainToolbar } from '@ui/components/MainToolbar';
import { StatusBar } from '@ui/components/StatusBar';
import { ConsoleDrawer } from '@ui/components/ConsoleDrawer';
import { FileDropLayer } from '@ui/components/FileDropLayer';
import { PipelinePanel } from '@ui/components/PipelinePanel';
import { FlythroughPanel } from '@ui/components/FlythroughPanel';
import { TutorialLayer } from '@ui/components/Tutorial';
import { ToastHost } from '@ui/components/ui';

/** Unified right-side Workbench host driven cleanly by TitleBar tabs (eliminates redundant Dockview tab clutter). */
const WorkbenchHost: React.FC = () => {
  const wb = useUiPrefsStore((s) => s.activeWorkbench);
  if (wb === 'process') return <ProcessingPanel />;
  if (wb === 'compare') return <RegistrationComparePanel />;
  if (wb === 'gis') return <GeoReconPanel />;
  return <InspectorPanel />;
};

const PANEL_COMPONENTS: Record<string, React.FunctionComponent<IDockviewPanelProps>> = {
  viewport: () => <ViewportPanel />,
  sceneTree: () => <SceneTreePanel />,
  workbench: () => <WorkbenchHost />,
  inspector: () => <InspectorPanel />,
  scalarHistogram: () => <ScalarHistogramPanel />,
  tools: () => <ToolsPanel />,
  pipeline: () => <PipelinePanel />,
  video: () => <FlythroughPanel />,
  processing: () => <ProcessingPanel />,
  registrationCompare: () => <RegistrationComparePanel />,
  geoRecon: () => <GeoReconPanel />,
  console: () => <ConsolePanel />,
};

/**
 * Builds the default layout. 10.12 P3: keeps the `viewport` panel (and so the live 3D engine,
 * its camera and GPU resources) when one exists, instead of `api.clear()` remounting it.
 */
function applyDefaultDockLayout(api: DockviewApi): void {
  let viewportPanel = api.getPanel('viewport');
  for (const panel of [...api.panels]) {
    if (panel.id !== 'viewport') api.removePanel(panel);
  }
  if (!viewportPanel) {
    api.clear();
    viewportPanel = api.addPanel({
      id: 'viewport',
      component: 'viewport',
      title: '3D Viewport',
    });
  }

  const dbTreePanel = api.addPanel({
    id: 'sceneTree',
    component: 'sceneTree',
    title: 'DB Tree',
    position: { referencePanel: viewportPanel, direction: 'left' },
    initialWidth: DEFAULT_LEFT_SIDEBAR_WIDTH,
  });

  api.addPanel({
    id: 'inspector',
    component: 'inspector',
    title: 'Properties',
    position: { referencePanel: dbTreePanel, direction: 'below' },
  });
  // BL-101: give the DB Tree a taller default share (~9–10 rows before scrolling) while keeping
  // plenty of room for Properties below.
  const defaultTreeHeight =
    typeof window !== 'undefined' ? Math.round(Math.max(280, Math.min(380, window.innerHeight * 0.38))) : 340;
  dbTreePanel.group.api.setSize({ width: DEFAULT_LEFT_SIDEBAR_WIDTH, height: defaultTreeHeight });
  applyLeftColumnConstraints(api);

  viewportPanel.api.setActive();
}

export const App: React.FC = () => {
  const theme = useUiPrefsStore((s) => s.theme);
  const zenMode = useUiPrefsStore((s) => s.zenMode);
  const setActiveWorkbench = useUiPrefsStore((s) => s.setActiveWorkbench);

  const dockApiRef = useRef<DockviewApi | null>(null);
  const bootDoneRef = useRef(false);
  const isSmokeRef = useRef(false);
  /** Resolves to whether the app was started by opening files. */
  const launchedWithFilesRef = useRef<Promise<boolean>>(Promise.resolve(false));

  const handleSelectWorkbench = useCallback((wb: WorkbenchId) => {
    selectWorkbench(wb);
  }, []);

  const handleResetLayout = useCallback(() => {
    // 10.12 P3: one stray click used to wipe a custom layout with no way back.
    if (
      !isSmokeRef.current &&
      typeof window.confirm === 'function' &&
      !window.confirm('Reset the panel layout to the default? Open tool panels will close.')
    ) {
      return;
    }
    try {
      localStorage.removeItem(LAYOUT_STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
    if (dockApiRef.current) {
      // Pin first: removing the old panels queues width fix-ups that read the pin.
      setPinnedLeftSidebarWidth(DEFAULT_LEFT_SIDEBAR_WIDTH);
      applyDefaultDockLayout(dockApiRef.current);
      setActiveWorkbench('inspect');
      useUiPrefsStore.getState().setZenMode(false);
      useSceneStore.getState().log('info', 'Reset Dockview workspace layout to default.');
    }
  }, [setActiveWorkbench]);

  const handleDockReady = useCallback(
    (event: DockviewReadyEvent) => {
      const api = event.api;
      dockApiRef.current = api;
      registerDockApi(api);

      let restored = false;
      try {
        const saved = localStorage.getItem(LAYOUT_STORAGE_KEY);
        if (saved) {
          const parsed = JSON.parse(saved);
          api.fromJSON(parsed);
          if (api.getPanel('viewport')) {
            restored = true;
          }
        }
      } catch {
        restored = false;
      }

      if (!restored) {
        setPinnedLeftSidebarWidth(DEFAULT_LEFT_SIDEBAR_WIDTH);
        applyDefaultDockLayout(api);
      } else {
        // Guard against a previously ballooned left sidebar saved in localStorage
        const leftPanel = api.getPanel('sceneTree') ?? api.getPanel('inspector');
        const restoredW = leftPanel?.group?.api?.width;
        if (typeof restoredW === 'number' && restoredW > 480) {
          leftPanel?.group?.api?.setSize({ width: DEFAULT_LEFT_SIDEBAR_WIDTH });
          setPinnedLeftSidebarWidth(DEFAULT_LEFT_SIDEBAR_WIDTH);
        } else if (typeof restoredW === 'number' && restoredW >= 200) {
          setPinnedLeftSidebarWidth(restoredW);
        }
        // Constraints are not part of Dockview's JSON: re-apply after every restore.
        applyLeftColumnConstraints(api);
        syncPinnedLeftWidthFromLayout(api);
      }

      api.onDidRemovePanel((panel) => {
        if (panel.id === 'workbench') {
          setActiveWorkbench('inspect');
        }
        handleDockPanelRemoved(api, panel.id);
      });

      api.onDidRemoveGroup(() => {
        handleDockPanelRemoved(api, 'rightGroup');
      });

      // Tab switches inside a group fire onDidActivePanelChange, not always a layout change.
      api.onDidActivePanelChange(() => refreshDockVisibility(api));
      api.onDidAddPanel(() => refreshDockVisibility(api));
      api.onDidRemovePanel(() => refreshDockVisibility(api));
      refreshDockVisibility(api);

      api.onDidLayoutChange(() => {
        refreshDockVisibility(api);
        syncPinnedLeftWidthFromLayout(api);
        try {
          localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(api.toJSON()));
        } catch {
          // ignore quota/private-mode errors
        }
      });
    },
    [setActiveWorkbench]
  );

  // 10.12 P2-4: Dockview re-lays out proportionally on a window resize (one frame after its own
  // ResizeObserver) without firing onDidLayoutChange. Its grid element's width is set by that
  // layout, so observing it runs right after Dockview laid out; then the left column gets its
  // pinned width back and the 3D viewport absorbs the whole change.
  const dockHostRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const host = dockHostRef.current;
    if (!host || typeof ResizeObserver !== 'function') return;
    let observed: Element | null = null;
    const ro = new ResizeObserver((entries) => {
      const api = dockApiRef.current;
      const w = entries[entries.length - 1]?.contentRect.width;
      if (api && typeof w === 'number') handleDockContainerLayout(api, w);
    });
    const attach = () => {
      const grid = host.querySelector('.dv-dockview');
      if (grid && grid !== observed) {
        if (observed) ro.unobserve(observed);
        observed = grid;
        ro.observe(grid);
      }
    };
    attach();
    const mo = new MutationObserver(attach);
    mo.observe(host, { childList: true, subtree: false });
    return () => {
      mo.disconnect();
      ro.disconnect();
    };
  }, []);

  // 11.8: results, warnings and errors become notifications; long jobs show on the taskbar button.
  useEffect(() => {
    const live = (): boolean => !isSmokeRef.current;
    const offFeedback = installFeedback(live);
    const offTaskbar = installTaskbarProgress((p, attention) => void window.cnori.setTaskProgress(p, attention), live);
    const offTip = installDescribeTip(live);
    return () => {
      offTip();
      offFeedback();
      offTaskbar();
    };
  }, []);

  // Sync unsaved-changes dirty flag to main process, handle close-save requests, and OS "Open With" launch files.
  useEffect(() => {
    let lastDirty = useSceneStore.getState().projectDirty;
    const unsubDirty = useSceneStore.subscribe((state) => {
      if (state.projectDirty === lastDirty) return;
      lastDirty = state.projectDirty;
      if (!isSmokeRef.current && window.cnori?.setDirtyState) {
        void window.cnori.setDirtyState(lastDirty);
      }
    });

    const offAnnotations = trackAnnotationEdits();

    const offCloseSave = window.cnori?.onCloseSaveRequested
      ? window.cnori.onCloseSaveRequested(() => {
          void saveProjectAction({ closeAfterSave: true });
        })
      : () => {};

    // Subscribe first, then fetch what is already waiting: no launch file can fall in between.
    const openWaitingLaunchFiles = (): void => {
      if (isSmokeRef.current || !window.cnori?.consumeLaunchFiles) return;
      launchedWithFilesRef.current = window.cnori.consumeLaunchFiles().then((paths) => {
        if (paths.length > 0) void openFilesAction(paths);
        return paths.length > 0;
      });
    };
    const offLaunch = window.cnori?.onLaunchFiles ? window.cnori.onLaunchFiles(openWaitingLaunchFiles) : () => {};
    openWaitingLaunchFiles();

    return () => {
      unsubDirty();
      offAnnotations();
      offCloseSave();
      offLaunch();
    };
  }, []);

  // Global CAD Keyboard Shortcuts (single owner: src/ui/shortcuts.ts)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      handleAppKeyDown(e);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // H-02 / H-03 / ADR-0001: native job events, real cancellation, engine lifecycle notices
  useEffect(() => {
    configureJobBridge({ cancel: (jobId) => window.cnori.cancelJob(jobId) });
    const offJobs = window.cnori.onJobEvent((jobId, ev) => useJobStore.getState().applyJobEvent(jobId, ev));
    const offEngine = window.cnori.onEngineEvent((ev) => {
      const store = useSceneStore.getState();
      store.log(
        'error',
        ev.type === 'restarted'
          ? `Native engine crashed and was restarted. ${ev.reason}`
          : `Native engine unavailable: ${ev.reason}`,
        ev.type === 'restarted'
          ? engineRestartedNote()
          : {
              title: 'The processing engine stopped working',
              message: 'Close ComparaNori and start it again.',
            }
      );
    });
    return () => {
      offJobs();
      offEngine();
      configureJobBridge({ cancel: null });
    };
  }, []);

  // Boot sequence: system info + smoke test harness OR initial demo cloud
  useEffect(() => {
    if (bootDoneRef.current) return;
    bootDoneRef.current = true;

    async function boot(): Promise<void> {
      const store = useSceneStore.getState();
      try {
        const [sys, isSmoke] = await Promise.all([
          window.cnori.getSystemInfo(),
          window.cnori.isSmokeTest(),
        ]);
        store.setSysInfo(sys);
        store.log(
          'info',
          `ComparaNori Native Engine v${sys.addonVersion} • ${sys.cpuBrand} (${sys.logicalCores}T, ${sys.simdLevel}, ${(sys.totalRamBytes / 1024 ** 3).toFixed(1)} GB RAM)`
        );

        isSmokeRef.current = isSmoke;
        if (isSmoke) {
          // Wait for ViewportEngine to mount inside Dockview
          let engine = getViewportEngine();
          for (let i = 0; i < 60 && !engine; ++i) {
            await new Promise((r) => setTimeout(r, 80));
            engine = getViewportEngine();
          }
          if (!engine) {
            throw new Error('ViewportEngine failed to initialize inside Dockview');
          }

          const query = new URLSearchParams(window.location.search);
          // 9.3b: bench the WebGL 2 fallback, as on a PC without WebGPU (the viewport remounts).
          if (query.get('backend') === 'webgl2' && engine.info.backend !== 'webgl2') {
            // As the Inspector does: a canvas that holds a WebGPU context cannot give a WebGL 2 one.
            store.updateRenderSettings({ rasterizerMode: 'webgl2' });
            store.setPreferredBackend('webgl2');
            requestViewportRemount();
            const old = engine;
            for (let i = 0; i < 100 && (getViewportEngine() === old || !getViewportEngine()); ++i) {
              await new Promise((r) => setTimeout(r, 80));
            }
            const next = getViewportEngine();
            if (!next || next.info.backend !== 'webgl2') throw new Error('bench: the viewport did not switch to WebGL 2');
            engine = next;
            await new Promise((r) => setTimeout(r, 300)); // budget + settings applied by the viewport
          }
          const rasterMode = query.get('rasterMode');
          if (rasterMode === 'webgpu-hqs' || rasterMode === 'webgpu-fast') {
            useSceneStore.getState().updateRenderSettings({ rasterizerMode: rasterMode });
          }
          // 9.3a: a bench may override the point budget the hardware tier chose.
          const benchBudget = Number(query.get('pointBudget') ?? '0');
          if (benchBudget > 0) {
            useSceneStore.getState().updateRenderSettings({ pointBudget: benchBudget });
            await new Promise((r) => setTimeout(r, 150)); // the viewport effect pushes it to the engine
          }
          const stressFile = query.get('stressFile');
          if (stressFile) {
            const res = await runStressBench(stressFile, Number(query.get('ramBudgetMb') ?? '0') || 0);
            await window.cnori.reportSmokeResult({
              ok: true,
              nativeLoaded: true,
              simdLevel: sys.simdLevel,
              gpuBackend: engine.info.backend,
              gpuDescription: engine.info.description,
              simdMinMaxValid: true,
              stress: { ...res, views: res.views as unknown as Array<Record<string, number | string | boolean>> },
            });
            return;
          }

          const benchParam = query.get('gpuBench');
          if (benchParam) {
            const rows = await runGpuBench(benchParam.split(',').map(Number).filter((x) => x > 0));
            await window.cnori.reportSmokeResult({
              ok: true,
              nativeLoaded: true,
              simdLevel: sys.simdLevel,
              gpuBackend: engine.info.backend,
              gpuDescription: engine.info.description,
              simdMinMaxValid: true,
              gpuBench: rows as unknown as Array<Record<string, number | string | boolean>>,
            });
            return;
          }

          const probe = await window.cnori.runSimdMinMaxProbe(65_539);
          const syn1 = await window.cnori.generateSyntheticCloud({
            pointCount: 120_000,
            seed: 42,
            includeRgb: true,
            includeIntensity: true,
          });
          const syn2 = await window.cnori.generateSyntheticCloud({
            pointCount: 80_000,
            seed: 99,
            includeRgb: true,
            includeIntensity: true,
          });
          const [oct1, oct2, hist1] = await Promise.all([
            window.cnori.buildOctree(syn1.cloud.id),
            window.cnori.buildOctree(syn2.cloud.id),
            window.cnori.computeScalarHistogram(syn1.cloud.id, 'Intensity', 64),
          ]);
          if (!hist1.valid || hist1.totalCount !== 120_000) {
            throw new Error(`Scalar histogram check failed: valid=${hist1.valid}, count=${hist1.totalCount}`);
          }

          const eid1 = store.addPointCloudEntity({
            name: syn1.cloud.name,
            cloudId: syn1.cloud.id,
            octreeMeta: oct1.meta,
            cloudSummary: syn1.cloud,
            recordUndo: true,
          });
          const eid2 = store.addPointCloudEntity({
            name: syn2.cloud.name,
            cloudId: syn2.cloud.id,
            octreeMeta: oct2.meta,
            cloudSummary: syn2.cloud,
            recordUndo: true,
          });

          // Exercise Undo/Redo on 4x4 transform
          store.applyMatrixTransform(eid2, buildTrsMatrix4(5, 0, 0, 0, 0, 15), 'Smoke Shift');
          useHistoryStore.getState().undo();
          useHistoryStore.getState().redo();

          // Exercise Phase 4: Native Octree Ray Picking, Clip Box Extraction, and SIMD Polygon Segmentation
          const b1 = oct1.meta.localBounds;
          const cx1 = 0.5 * (b1.minX + b1.maxX);
          const cy1 = 0.5 * (b1.minY + b1.maxY);
          const cz1 = 0.5 * (b1.minZ + b1.maxZ);
          const pickHit = await window.cnori.pickPointOctree(oct1.meta.octreeId, syn1.cloud.id, {
            rayOrigin: [cx1, cy1, b1.maxZ + 20],
            rayDir: [0, 0, -1],
            coneTanHalfAngle: 0.2,
          });
          if (!pickHit.hit) {
            throw new Error('Phase 4 smoke check failed: octree ray pick missed cloud center');
          }

          const clipRes = await window.cnori.clipCloudByBox(
            syn1.cloud.id,
            computeClipBoxParams({
              center: [cx1, cy1, cz1],
              halfExtents: [5, 5, 5],
              rotDeg: [0, 0, 0],
              invert: false,
            }),
            undefined,
            false
          );
          if (clipRes.clouds.length === 0 || clipRes.clouds[0].pointCount <= 0) {
            throw new Error('Phase 4 smoke check failed: clipCloudByBox returned 0 points');
          }

          // Wait for React effect -> ViewportEngine.syncSceneLayers, then frame and drive streaming frames
          await new Promise((r) => setTimeout(r, 120));
          engine.fitToEntities([eid1, eid2]);
          let st = engine.getStats();
          for (let attempt = 0; attempt < 20; ++attempt) {
            engine.renderFrameNow();
            st = engine.getStats();
            if (st.renderedPoints > 0) break;
            await new Promise((r) => setTimeout(r, 40));
          }

          // Verify Phase 4 High-Res 1x transparent snapshot capture works cleanly on active GPU backend
          const snap = await engine.captureHighResSnapshot({
            scale: 1,
            transparentBg: true,
            showScaleBar: true,
            showTriad: true,
            showColorBar: false,
          });
          if (snap.pngBytes.byteLength < 100) {
            throw new Error('Phase 4 smoke check failed: snapshot PNG was empty');
          }

          // Exercise Phase 5: Cloud DNA Auto-Tuner & SF Calculator on active cloud
          const dna = await window.cnori.computeCloudDna(syn1.cloud.id);
          if (!dna.ok || dna.spacingP50 <= 0) {
            throw new Error('Phase 5 smoke check failed: Cloud DNA returned invalid spacing');
          }
          const sfRes = await window.cnori.evaluateSfExpression(syn1.cloud.id, 'sqrt(X^2 + Y^2)', 'SmokeRadial');
          if (sfRes.fieldName !== 'SmokeRadial') {
            throw new Error('Phase 5 smoke check failed: SF Calculator failed');
          }

          // Exercise Phase 6: Hybrid Triangle Mesh, Signed C2M, and Point-Pair Alignment
          const demoMesh = await window.cnori.createDemoMesh('icosphere', 5.0, 2, 'SmokeSphere');
          const meshEid = store.addMeshEntity({ name: demoMesh.name, meshSummary: demoMesh, recordUndo: false });
          const c2mRes = await window.cnori.computeC2MDistance(demoMesh.id, syn1.cloud.id, { signedDistance: true }, null, null);
          if (!c2mRes.ok || c2mRes.validCount !== 120_000) {
            throw new Error(`Phase 6 smoke check failed: C2M validCount=${c2mRes.validCount}`);
          }
          // Let React sync the mesh into ViewportEngine and render one hybrid frame
          await new Promise((r) => setTimeout(r, 80));
          engine.renderFrameNow();

          // Exercise Phase 7: CSF Ground Classification, 2.5D Rasterize DEM, and 2.5D Volume
          const csfSmoke = await window.cnori.runCsf(syn1.cloud.id, {
            preset: 'relief',
            clothResolution: 1.5,
            maxIterations: 80,
            classThreshold: 0.5,
            generateClothMesh: true,
          });
          if (!csfSmoke.ok || csfSmoke.groundCount + csfSmoke.offGroundCount !== 120_000) {
            throw new Error(`Phase 7 smoke check failed: CSF counts=${csfSmoke.groundCount}+${csfSmoke.offGroundCount}`);
          }
          const demSmoke = await window.cnori.rasterizeCloud(syn1.cloud.id, {
            gridStep: 1.5,
            generateHillshade: true,
            generateCloud: false,
            contourInterval: 2.0,
          });
          if (!demSmoke.ok || demSmoke.validCells <= 0) {
            throw new Error(`Phase 7 smoke check failed: DEM validCells=${demSmoke.validCells}`);
          }
          const volSmoke = await window.cnori.computeVolume2d5(null, syn1.cloud.id, {
            gridStep: 1.5,
            useConstantPlane: true,
            constantPlaneZ: 0.0,
            generateDiffCloud: false,
          }, null, null);
          if (!volSmoke.ok || volSmoke.validCells <= 0) {
            throw new Error(`Phase 7 smoke check failed: Volume validCells=${volSmoke.validCells}`);
          }

          // H-07: rasters are released explicitly; a deleted entity frees its native data once the
          // delete leaves the undo history.
          const regBefore = await window.cnori.getRegistryStats();
          await window.cnori.removeRaster(demSmoke.rasterId);
          await window.cnori.removeRaster(volSmoke.rasterId);
          store.removeEntities([meshEid]);
          useHistoryStore.getState().clear();
          await new Promise((r) => setTimeout(r, 50));
          const regAfter = await window.cnori.getRegistryStats();
          if (regAfter.rasters !== regBefore.rasters - 2 || regAfter.meshes !== regBefore.meshes - 1) {
            throw new Error(
              `H-07 smoke check failed: rasters ${regBefore.rasters}->${regAfter.rasters}, meshes ${regBefore.meshes}->${regAfter.meshes}`
            );
          }

          const gpuErr = engine.getLastGpuError();

          // H-16: what the rasterizer actually drew (transparent background → alpha marks coverage).
          const snapshotPixels = async (): Promise<{ px: Uint8ClampedArray; width: number; height: number }> => {
            const snap = await engine.captureHighResSnapshot({
              scale: 1,
              transparentBg: true,
              showScaleBar: false,
              showTriad: false,
              showColorBar: false,
            });
            const bmp = await createImageBitmap(new Blob([new Uint8Array(snap.pngBytes)], { type: 'image/png' }));
            const canvas = document.createElement('canvas');
            canvas.width = bmp.width;
            canvas.height = bmp.height;
            const ctx = canvas.getContext('2d')!;
            ctx.drawImage(bmp, 0, 0);
            return { px: ctx.getImageData(0, 0, canvas.width, canvas.height).data, width: canvas.width, height: canvas.height };
          };
          const { px, width: covW, height: covH } = await snapshotPixels();
          const cv = { width: covW, height: covH };
          let covered = 0;
          const sum = [0, 0, 0];
          for (let i = 0; i < px.length; i += 4) {
            if (px[i + 3] === 0) continue;
            covered += 1;
            sum[0] += px[i];
            sum[1] += px[i + 1];
            sum[2] += px[i + 2];
          }
          const imageCoverage = {
            covered,
            total: cv.width * cv.height,
            meanRgb: sum.map((v) => +(v / Math.max(covered, 1)).toFixed(2)) as [number, number, number],
          };
          const coverageOk = covered > imageCoverage.total * 0.02;

          // H-34: a polyline set draws in its vertices' colour through the depth-tested line pass.
          // Magenta lines above the cloud; magenta pixels must appear, and go again on removal.
          const magenta = (p: Uint8ClampedArray): number => {
            let n = 0;
            for (let i = 0; i < p.length; i += 4) if (p[i + 3] > 0 && p[i] > 200 && p[i + 1] < 60 && p[i + 2] > 200) n += 1;
            return n;
          };
          const lb = syn1.cloud.localBounds;
          const ringZ = lb.maxZ + 1;
          const ring = [
            [lb.minX, lb.minY], [lb.maxX, lb.minY], [lb.maxX, lb.maxY], [lb.minX, lb.maxY],
          ];
          const lineVerts = new Float32Array(ring.length * 10);
          ring.forEach(([x, y], k) => lineVerts.set([x, y, ringZ, 0, 0, 1, 1, 0, 1, ringZ], k * 10));
          // BL-074: magenta pixel count and centroid, to compare where two line sets are drawn.
          const magentaAt = (p: Uint8ClampedArray, w: number): { n: number; cx: number; cy: number } => {
            let n = 0, sx = 0, sy = 0;
            for (let i = 0, k = 0; i < p.length; i += 4, ++k) {
              if (p[i + 3] > 0 && p[i] > 200 && p[i + 1] < 60 && p[i + 2] > 200) {
                n += 1;
                sx += k % w;
                sy += Math.floor(k / w);
              }
            }
            return { n, cx: n > 0 ? sx / n : NaN, cy: n > 0 ? sy / n : NaN };
          };
          const magentaBefore = magenta((await snapshotPixels()).px);
          const lineEid = store.addPolylineEntity({
            name: 'SmokeLines',
            vectorData: {
              sourcePath: '',
              crsWkt: '',
              polylineCount: 1,
              vertexCount: 4,
              globalShift: syn1.cloud.globalShift,
              layers: ['smoke'],
              geometry: {
                vertices: lineVerts,
                lineIndices: new Uint32Array([0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3]),
                localBounds: { minX: lb.minX, minY: lb.minY, minZ: ringZ, maxX: lb.maxX, maxY: lb.maxY, maxZ: ringZ, valid: true },
              },
            },
            recordUndo: false,
          });
          await new Promise((r) => setTimeout(r, 100));
          const withSnap = await snapshotPixels();
          const magentaWith = magenta(withSnap.px);
          const ringSame = magentaAt(withSnap.px, withSnap.width);
          store.removeEntities([lineEid]);
          useHistoryStore.getState().clear();
          await new Promise((r) => setTimeout(r, 100));
          const magentaAfter = magenta((await snapshotPixels()).px);
          const polylines = { magentaBefore, magentaWith, magentaAfter };
          const polylinesOk = magentaWith > 200 && magentaWith > 10 * (magentaBefore + 1) && magentaAfter <= magentaBefore;

          // BL-074: the same ring stored with another global shift (its local vertices moved by the
          // difference, integers so float32 keeps them) is the same absolute geometry. It must be
          // drawn on the same pixels; before BL-074 it was drawn offset by the shift difference.
          const dShift: [number, number, number] = [
            Math.ceil(0.4 * (lb.maxX - lb.minX)),
            -Math.ceil(0.3 * (lb.maxY - lb.minY)),
            2,
          ];
          const sh0 = syn1.cloud.globalShift;
          const shiftedVerts = new Float32Array(ring.length * 10);
          ring.forEach(([x, y], k) =>
            shiftedVerts.set([x - dShift[0], y - dShift[1], ringZ - dShift[2], 0, 0, 1, 1, 0, 1, ringZ - dShift[2]], k * 10)
          );
          const shiftedEid = store.addPolylineEntity({
            name: 'SmokeLinesShifted',
            vectorData: {
              sourcePath: '',
              crsWkt: '',
              polylineCount: 1,
              vertexCount: 4,
              globalShift: [sh0[0] + dShift[0], sh0[1] + dShift[1], sh0[2] + dShift[2]],
              layers: ['smoke'],
              geometry: {
                vertices: shiftedVerts,
                lineIndices: new Uint32Array([0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3]),
                localBounds: {
                  minX: lb.minX - dShift[0], minY: lb.minY - dShift[1], minZ: ringZ - dShift[2],
                  maxX: lb.maxX - dShift[0], maxY: lb.maxY - dShift[1], maxZ: ringZ - dShift[2], valid: true,
                },
              },
            },
            recordUndo: false,
          });
          await new Promise((r) => setTimeout(r, 100));
          const shiftedSnap = await snapshotPixels();
          const ringShifted = magentaAt(shiftedSnap.px, shiftedSnap.width);
          store.removeEntities([shiftedEid]);
          useHistoryStore.getState().clear();
          await new Promise((r) => setTimeout(r, 100));
          const shiftReconcile = {
            magentaSameShift: ringSame.n,
            magentaOtherShift: ringShifted.n,
            centroidDistPx: +Math.hypot(ringShifted.cx - ringSame.cx, ringShifted.cy - ringSame.cy).toFixed(2),
          };
          const shiftOk =
            ringShifted.n > 200 &&
            Math.abs(ringShifted.n - ringSame.n) <= 0.1 * ringSame.n &&
            shiftReconcile.centroidDistPx <= 2;

          // H-19: render on demand. The smoke window is hidden (rAF is throttled), so drive the
          // scheduled tick directly: let streaming settle, then an idle view must render nothing,
          // and a camera move must render exactly once.
          for (let i = 0; i < 100; ++i) {
            const rendered = engine.pumpScheduledFrame();
            if (!rendered) break;
            await new Promise((r) => setTimeout(r, 30));
          }
          const sched0 = engine.getFrameSchedulerStats();
          let idleRendered = 0;
          for (let i = 0; i < 30; ++i) if (engine.pumpScheduledFrame()) idleRendered += 1;
          engine.camera.orbit(15, 0);
          const movedRendered = engine.pumpScheduledFrame() && !engine.pumpScheduledFrame();
          const sched1 = engine.getFrameSchedulerStats();
          const idleFramesSkipped = sched1.skipped - sched0.skipped;
          const idleOk = idleRendered === 0 && movedRendered;
          st = engine.getStats();

          // H-20: a lost GPU device is recovered by a fresh renderer.
          let deviceLossRecovered: boolean | undefined;
          if (engine.info.backend === 'webgpu') {
            engine.simulateDeviceLoss();
            let next = getViewportEngine();
            for (let i = 0; i < 120; ++i) {
              if (next && next !== engine && next.getStats().renderedPoints > 0) break;
              await new Promise((r) => setTimeout(r, 80));
              next = getViewportEngine();
            }
            deviceLossRecovered =
              !!next && next !== engine && next.info.backend === 'webgpu' && next.getStats().renderedPoints > 0;
          }

          // H-23: last, so every CSP violation the smoke scene caused has been recorded.
          const security = await runSecurityProbe();

          const ok =
            security.ok &&
            probe.valid &&
            engine.info.backend !== 'none' &&
            st.visibleClouds === 2 &&
            st.renderedPoints > 0 &&
            gpuErr === null &&
            idleOk &&
            coverageOk &&
            polylinesOk &&
            shiftOk &&
            deviceLossRecovered !== false;

          await window.cnori.reportSmokeResult({
            ok,
            nativeLoaded: true,
            simdLevel: sys.simdLevel,
            gpuBackend: engine.info.backend,
            gpuDescription: engine.info.description,
            viewportReadyEpochMs: getViewportReadyEpochMs() ?? undefined,
            rasterizerMode: st.rasterizerMode,
            octreePoints: oct1.meta.totalPoints + oct2.meta.totalPoints,
            octreeNodes: oct1.meta.nodeCount + oct2.meta.nodeCount,
            renderedPoints: st.renderedPoints,
            visibleClouds: st.visibleClouds,
            simdMinMaxValid: probe.valid,
            idleFramesSkipped,
            imageCoverage,
            polylines,
            shiftReconcile,
            deviceLossRecovered,
            security,
            error:
              gpuErr ??
              (ok
                ? undefined
                : `visibleClouds=${st.visibleClouds}, renderedPoints=${st.renderedPoints}, idleOk=${idleOk}, polylines=${JSON.stringify(polylines)} ${JSON.stringify(sched0)}->${JSON.stringify(sched1)}, deviceLossRecovered=${deviceLossRecovered}, security=${JSON.stringify(security)}`),
          });
          return;
        }

        offerTutorial((await launchedWithFilesRef.current) || useUiPrefsStore.getState().loadSampleOnStartup);
        // Normal interactive launch: show clean Welcome Overlay by default; auto-load 1M sample only if enabled in Settings
        if (
          useUiPrefsStore.getState().loadSampleOnStartup &&
          Object.keys(useSceneStore.getState().entities).length === 0
        ) {
          await generateSyntheticAction(1_000_000);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        store.log('error', `Startup error: ${msg}`);
        if (await window.cnori.isSmokeTest()) {
          await window.cnori.reportSmokeResult({
            ok: false,
            nativeLoaded: false,
            simdLevel: 'UNKNOWN',
            gpuBackend: 'none',
            gpuDescription: 'Error',
            simdMinMaxValid: false,
            error: msg,
          });
        }
      }
    }

    void boot();
  }, []);

  const dockThemeClass = isLightTheme(theme) ? 'dockview-theme-light' : 'dockview-theme-dark';

  return (
    <div className={`app-shell${zenMode ? ' zen-mode' : ''}`}>
      <TitleBar
        onSelectWorkbench={handleSelectWorkbench}
        onResetLayout={handleResetLayout}
      />
      <MainToolbar />

      <main className="workspace-dock" ref={dockHostRef}>
        <DockviewReact
          className={`${dockThemeClass} cnori-dockview`}
          components={PANEL_COMPONENTS}
          onReady={handleDockReady}
        />
      </main>

      <ConsoleDrawer />
      <StatusBar onResetLayout={handleResetLayout} />

      <CommandPalette
        onResetLayout={handleResetLayout}
        onSelectWorkbench={handleSelectWorkbench}
      />
      <SettingsModal onResetLayout={handleResetLayout} />
      <HelpModal />
      <TransformModal />
      <ToastHost />
      <TutorialLayer />
      <FileDropLayer />
    </div>
  );
};
