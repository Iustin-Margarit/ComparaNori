import React, { useEffect, useMemo, useRef, useState } from 'react';
import { computeAdaptiveHardwareBudget, resolveGpuMemory } from '@shared/ipc';
import { DeviceLossPolicy } from '@engine/deviceLossPolicy';
import {
  ViewportEngine,
  type SceneCloudLayer,
  type SceneLineLayer,
  type SceneMeshLayer,
} from '@engine/viewportEngine';
import { computeClipBoxParams } from '@engine/tools/interactiveMath';
import type { GpuBrushSphere, GpuToolOverlayState } from '@engine/webgpu/computeRasterizer';
import {
  displayTransformOf,
  isEntityEffectivelyVisible,
  polylineLayersOf,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { useFlythroughStore } from '@ui/stores/flythroughStore';
import { colorBarRange, rampField } from '@ui/components/colorRange';
import { scalarHudTitle } from '@ui/components/histogramBinding';
import { isViewportBgLight, useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { cancelDrag, drawsWithLeftButton } from '@ui/viewportDrag';
import { MAX_BRUSH_STROKES } from '@engine/tools/segmentShape';
import { ViewportOverlay } from '@ui/components/ViewportOverlay';
import { ViewStrip } from '@ui/components/viewport/ViewStrip';
import { ActiveToolBar } from '@ui/components/viewport/ActiveToolBar';
import { ScalarRampHud } from '@ui/components/viewport/ScalarRampHud';
import {
  WelcomeOverlay,
  shouldShowWelcomeOverlay,
} from '@ui/components/viewport/WelcomeOverlay';
import { formatTelemetryStatus } from '@ui/components/viewport/telemetryFormat';
import {
  registerViewportEngine,
  markViewportReady,
} from '@ui/actions/workspaceActions';
import { keepEngineCacheBudget } from '@ui/engineCacheBudget';

/** H-20: shared across remounts, so repeated device losses are noticed. */
const deviceLossPolicy = new DeviceLossPolicy();

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(0)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function formatCompactPoints(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(0)}k`;
  return String(n);
}

export const ViewportPanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  // BL-074: every layer is drawn in the scene frame (absolute − sceneOrigin).
  const sceneOrigin = useSceneStore((s) => s.sceneOrigin);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const unit = useSceneStore((s) => s.lengthUnit);
  const renderSettings = useSceneStore((s) => s.renderSettings);
  const preferredBackend = useSceneStore((s) => s.preferredBackend);
  const stats = useSceneStore((s) => s.stats);

  const activeTool = useToolStore((s) => s.activeTool);
  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const clipBox = useToolStore((s) => s.clipBox);
  const segPolyNdc = useToolStore((s) => s.segPolyNdc);
  const segView = useToolStore((s) => s.segView);
  const segPreviewHighlight = useToolStore((s) => s.segPreviewHighlight);
  const brushStrokes = useToolStore((s) => s.brushStrokes);
  const brushCursorWorld = useToolStore((s) => s.brushCursorWorld);
  const brushRadius = useToolStore((s) => s.brushRadius);
  const brushEraseMode = useToolStore((s) => s.brushEraseMode);
  const theme = useUiPrefsStore((s) => s.theme);
  const viewportBgPreset = useUiPrefsStore((s) => s.viewportBgPreset);
  const zenMode = useUiPrefsStore((s) => s.zenMode);
  const setZenMode = useUiPrefsStore((s) => s.setZenMode);
  const showTelemetryHud = useUiPrefsStore((s) => s.showTelemetryHud);
  const showColorLegend = useUiPrefsStore((s) => s.showColorLegend);
  const setShowColorLegend = useUiPrefsStore((s) => s.setShowColorLegend);
  const showControlsHint = useUiPrefsStore((s) => s.showControlsHint);
  const controlsHintDismissed = useUiPrefsStore((s) => s.controlsHintDismissed);
  const dismissControlsHint = useUiPrefsStore((s) => s.dismissControlsHint);

  const filming = useFlythroughStore((s) => s.jobId !== null);
  const [canvasKey, setCanvasKey] = useState(0);
  const containerRef = useRef<HTMLDivElement | null>(null);

  // 11.8: notifications sit over the 3D view, where the result shows, not over the tool panels.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const place = (): void => {
      const r = el.getBoundingClientRect();
      if (r.width < 1) return;
      const root = document.documentElement.style;
      root.setProperty('--vp-right', `${Math.max(0, Math.round(window.innerWidth - r.right))}px`);
      root.setProperty('--vp-bottom', `${Math.max(0, Math.round(window.innerHeight - r.bottom))}px`);
      root.setProperty('--vp-width', `${Math.round(r.width)}px`);
    };
    const ro = new ResizeObserver(place);
    ro.observe(el);
    window.addEventListener('resize', place);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', place);
    };
  }, []);
  const [smokeState, setSmokeState] = useState<'pending' | 'smoke' | 'interactive'>('pending');
  const [viewportIdle, setViewportIdle] = useState(true);

  useEffect(() => {
    let alive = true;
    void window.cnori
      .isSmokeTest()
      .then((smoke) => {
        if (alive) setSmokeState(smoke ? 'smoke' : 'interactive');
      })
      .catch(() => {
        if (alive) setSmokeState('interactive');
      });
    return () => {
      alive = false;
    };
  }, []);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<ViewportEngine | null>(null);

  // Build GPU scene layer list from Zustand DB tree
  const sceneLayers: SceneCloudLayer[] = useMemo(() => {
    const out: SceneCloudLayer[] = [];
    for (const ent of Object.values(entities)) {
      if (ent.kind !== 'pointcloud' || !ent.octreeMeta) continue;
      out.push({
        entityId: ent.id,
        octreeMeta: ent.octreeMeta,
        visible: isEntityEffectivelyVisible(entities, ent.id),
        transform: displayTransformOf(ent, sceneOrigin),
        display: ent.display,
      });
    }
    return out;
  }, [entities, sceneOrigin]);

  const layersRef = useRef<SceneCloudLayer[]>(sceneLayers);
  layersRef.current = sceneLayers;

  const meshLayers: SceneMeshLayer[] = useMemo(() => {
    const out: SceneMeshLayer[] = [];
    for (const ent of Object.values(entities)) {
      if (ent.kind !== 'mesh' || ent.meshId == null || !ent.meshSummary) continue;
      const disp = ent.meshDisplay ?? {
        shadingMode: 'pbr' as const,
        wireframe: false,
        colorRamp: 'turbo' as const,
        uniformColor: [0.85, 0.90, 0.96] as [number, number, number],
      };
      out.push({
        entityId: ent.id,
        meshId: ent.meshId,
        meshVersion: ent.meshVersion ?? 1,
        meshSummary: ent.meshSummary,
        visible: isEntityEffectivelyVisible(entities, ent.id),
        transform: displayTransformOf(ent, sceneOrigin),
        shadingMode: disp.shadingMode,
        wireframe: disp.wireframe,
        colorRamp: disp.colorRamp,
        uniformColor: disp.uniformColor,
      });
    }
    return out;
  }, [entities, sceneOrigin]);

  const meshLayersRef = useRef<SceneMeshLayer[]>(meshLayers);
  meshLayersRef.current = meshLayers;

  // H-34: DXF / SHP polyline sets.
  const lineLayers: SceneLineLayer[] = useMemo(() => polylineLayersOf(entities, sceneOrigin), [entities, sceneOrigin]);
  const lineLayersRef = useRef<SceneLineLayer[]>(lineLayers);
  lineLayersRef.current = lineLayers;

  const settingsRef = useRef(renderSettings);
  settingsRef.current = renderSettings;

  const toolOverlay: GpuToolOverlayState = useMemo(() => {
    const clipParams = computeClipBoxParams(clipBox);
    const spheres: GpuBrushSphere[] = brushStrokes.map((st) => ({
      cx: st.center[0],
      cy: st.center[1],
      cz: st.center[2],
      radius: st.erase ? -st.radius : st.radius,
    }));
    if (activeTool === 'segment-brush' && brushCursorWorld && spheres.length < MAX_BRUSH_STROKES) {
      spheres.push({
        cx: brushCursorWorld[0],
        cy: brushCursorWorld[1],
        cz: brushCursorWorld[2],
        radius: brushEraseMode ? -brushRadius : brushRadius,
      });
    }
    const highlightMode: GpuToolOverlayState['highlightMode'] = !segPreviewHighlight
      ? 'none'
      : activeTool === 'segment-brush' && spheres.length > 0
        ? 'brush'
        : (activeTool === 'segment-polygon' ||
              activeTool === 'segment-rect' ||
              activeTool === 'segment-lasso') &&
            segPolyNdc.length >= 3
          ? 'polygon'
          : 'none';

    return {
      clipEnabled: clipBoxEnabled,
      clipInvert: clipParams.invert,
      clipInvMatrixRowMajor: clipParams.invMatrix,
      clipHalfExtents: clipParams.halfExtents,
      highlightMode,
      polyNdcX: segPolyNdc.map((p) => p.x),
      polyNdcY: segPolyNdc.map((p) => p.y),
      polyView: segView,
      brushSpheres: spheres,
    };
  }, [
    clipBoxEnabled,
    clipBox,
    activeTool,
    segPolyNdc,
    segView,
    segPreviewHighlight,
    brushStrokes,
    brushCursorWorld,
    brushRadius,
    brushEraseMode,
  ]);
  const toolOverlayRef = useRef(toolOverlay);
  toolOverlayRef.current = toolOverlay;

  // Mount/remount GPU ViewportEngine when backend preference changes
  useEffect(() => {
    let cancelled = false;
    let offCacheBudget: (() => void) | null = null;

    async function init(): Promise<void> {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const store = useSceneStore.getState();
      const sys = store.sysInfo ?? (await window.cnori.getSystemInfo());
      if (cancelled) return;
      if (!store.sysInfo) store.setSysInfo(sys);

      const engine = await ViewportEngine.create(
        canvas,
        preferredBackend,
        (octreeId, nodeIds) => window.cnori.fetchOctreeTilesBatch(octreeId, nodeIds),
        settingsRef.current,
        2_400 * 1024 * 1024
      );
      if (cancelled) {
        engine.dispose();
        return;
      }

      // H-20: the VRAM budget follows the GPU's real memory (OS adapter list), not only its limits.
      const gpuMemory = resolveGpuMemory(engine.info.vendor, sys.gpuAdapters);
      const budget = computeAdaptiveHardwareBudget(
        sys.totalRamBytes,
        engine.info.backend,
        engine.info.maxBufferSize,
        gpuMemory
      );
      store.log(
        'info',
        `GPU budget: ${(budget.maxVramBudgetBytes / 1024 ** 2).toFixed(0)} MB tiles (${budget.vramSource}${
          gpuMemory ? `, ${gpuMemory.description}: ${(gpuMemory.dedicatedBytes / 1024 ** 2).toFixed(0)} MB dedicated` : ''
        })`
      );
      engine.onDeviceLost = (reason) => {
        const action = deviceLossPolicy.record(performance.now());
        const st = useSceneStore.getState();
        if (action === 'fallback') {
          st.log('error', `GPU device lost repeatedly (${reason}); switching the viewport to WebGL 2.`, {
            title: 'The graphics driver keeps failing',
            message: 'Switched to the compatible renderer (WebGL 2). Your data is safe.',
          });
          st.setPreferredBackend('webgl2');
        } else {
          st.log('error', `GPU device lost (${reason}); re-creating the viewport renderer.`, {
            title: 'The graphics driver was reset',
            message: 'The 3D view is being restored. Your data is safe.',
          });
          setCanvasKey((k) => k + 1);
        }
      };
      engine.setVramBudget(budget.maxVramBudgetBytes);
      // H-09: the same adaptive budget caps the native engine's KD-tree + packed-tile caches
      // (re-sent after an engine restart).
      offCacheBudget?.();
      offCacheBudget = keepEngineCacheBudget(window.cnori, budget.maxRamCacheBytes);
      engine.updateSettings({
        pointBudget: budget.targetPointBudget,
        rasterizerMode:
          engine.info.backend === 'webgpu'
            ? settingsRef.current.rasterizerMode === 'webgl2'
              ? 'webgpu-hqs'
              : settingsRef.current.rasterizerMode
            : 'webgl2',
      });

      engine.updateToolOverlay(toolOverlayRef.current);

      engineRef.current = engine;
      // 11.0 review U-02: a rendered frame publishes its counts (at most 4 per second, the same
      // rate as the HUD timer), so the HUD never lags the picture.
      let lastStatsPush = 0;
      let lastTotal = -1;
      engine.onFrameStats = (st) => {
        const t = performance.now();
        // A cloud added or removed always shows at once; streaming refinement at most 4 per second.
        if (t - lastStatsPush < 250 && st.totalPoints === lastTotal) return;
        lastStatsPush = t;
        lastTotal = st.totalPoints;
        useSceneStore.getState().setStats({ ...st });
      };
      engine.setFlyKeysEnabled(useToolStore.getState().activeTool !== 'gizmo');
      engine.setLeftDragDisabled(drawsWithLeftButton());
      registerViewportEngine(engine, () => setCanvasKey((k) => k + 1));
      // 9.3b: the cold-start SLA ends when the first frame is on screen (not awaited).
      engine.renderFrameNow();
      void engine.waitGpuIdle().then(markViewportReady);
      store.setGpuInfo(engine.info);
      store.updateRenderSettings({
        pointBudget: budget.targetPointBudget,
        rasterizerMode:
          engine.info.backend === 'webgpu'
            ? settingsRef.current.rasterizerMode === 'webgl2'
              ? 'webgpu-hqs'
              : settingsRef.current.rasterizerMode
            : 'webgl2',
      });

      if (layersRef.current.length > 0 || meshLayersRef.current.length > 0 || lineLayersRef.current.length > 0) {
        engine.syncSceneLayers(layersRef.current);
        engine.syncMeshLayers(meshLayersRef.current, (meshId) => window.cnori.getMeshBuffers(meshId));
        engine.syncLineLayers(lineLayersRef.current);
        engine.fitToEntities();
        engine.renderFrameNow();
      }
    }

    void init();

    let lastRenderedFrames = -1;
    let idleTicks = 0;
    const hudTimer = window.setInterval(() => {
      const eng = engineRef.current;
      if (eng) {
        const rendered = eng.getFrameSchedulerStats().rendered;
        if (rendered === lastRenderedFrames) {
          idleTicks += 1;
        } else {
          lastRenderedFrames = rendered;
          idleTicks = 0;
        }
        const isIdleNow = idleTicks >= 2;
        setViewportIdle((prev) => (prev === isIdleNow ? prev : isIdleNow));
        if (useUiPrefsStore.getState().viewportIdle !== isIdleNow) {
          useUiPrefsStore.getState().setViewportIdle(isIdleNow);
        }
        useSceneStore.getState().setStats(eng.getStats());
      }
    }, 250);

    return () => {
      cancelled = true;
      offCacheBudget?.();
      window.clearInterval(hudTimer);
      cancelDrag(); // the next engine starts with a new view and does not know the dragged item
      registerViewportEngine(null);
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, [preferredBackend, canvasKey]);

  // Sync Scene Tree layers & global render settings instantaneously (zero re-init!)
  useEffect(() => {
    engineRef.current?.syncSceneLayers(sceneLayers);
  }, [sceneLayers]);

  useEffect(() => {
    engineRef.current?.syncMeshLayers(meshLayers, (meshId) => window.cnori.getMeshBuffers(meshId));
  }, [meshLayers]);

  useEffect(() => {
    engineRef.current?.syncLineLayers(lineLayers);
  }, [lineLayers]);

  useEffect(() => {
    engineRef.current?.updateSettings(renderSettings);
  }, [renderSettings]);

  // 10.12 P2-9: G/R/S belong to the gizmo while it is active, so WASD/QE flying is off.
  useEffect(() => {
    engineRef.current?.setFlyKeysEnabled(activeTool !== 'gizmo');
  }, [activeTool]);

  // Phase 4: the clipping box and the highlight of the selection are drawn by the GPU.
  useEffect(() => {
    engineRef.current?.updateToolOverlay(toolOverlay);
  }, [toolOverlay]);

  // Determine if selected cloud uses a scalar/elevation ramp so we show the live GPU color bar
  // 10.12 P3: the colour ramp HUD describes what is on screen, so not for a hidden cloud.
  const selectedCloud = selectedIds
    .map((id) => entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.octreeMeta && isEntityEffectivelyVisible(entities, e.id));
  const showColorBar = selectedCloud !== undefined && rampField(selectedCloud.display.colorMode, selectedCloud.octreeMeta) !== null;
  const bar = selectedCloud ? colorBarRange(selectedCloud) : null;

  const entityCount = Object.keys(entities).length;
  const showWelcome =
    smokeState === 'interactive' && shouldShowWelcomeOverlay(entityCount, false);
  const vpLight = isViewportBgLight(viewportBgPreset, theme);

  return (
    <div className="viewport-frame">
      <div className="viewport-stage-col">
        <ActiveToolBar />
        <div
          className="viewport-container"
          data-guide="view"
          data-tool={activeTool}
          data-vp-tone={vpLight ? 'light' : 'dark'}
          ref={containerRef}
        >
          <canvas
            key={canvasKey}
            ref={canvasRef}
            className="viewport-canvas"
            onPointerDown={() => {
              if (!controlsHintDismissed) dismissControlsHint();
            }}
          />
          <ViewportOverlay />

          {filming && (
            <div className="vp-film-cover">
              <div className="vp-hud">Making the video. You can use the 3D view again when it is done.</div>
            </div>
          )}

          {showColorLegend && showColorBar && selectedCloud && bar && (
            <ScalarRampHud
              title={scalarHudTitle(selectedCloud, unit)}
              ramp={selectedCloud.display.colorRamp}
              minVal={bar.min}
              maxVal={bar.max}
              onClose={() => setShowColorLegend(false)}
            />
          )}

          {showTelemetryHud && stats && (() => {
            const telem = formatTelemetryStatus(stats, viewportIdle);
            const modeTag =
              stats.rasterizerMode === 'webgpu-hqs'
                ? 'WGPU-HQS'
                : stats.rasterizerMode === 'webgpu-fast'
                  ? 'WGPU-FAST'
                  : 'WEBGL2';
            return (
              <div className="vp-telemetry-plain" aria-hidden="true">
                <span className={`vp-fps-dot${telem.state !== 'ok' ? ` ${telem.state}` : ''}`} />
                <span className="vp-telemetry-strong">{telem.label}</span>
                <span className="vp-telemetry-sep">|</span>
                <span>
                  {formatCompactPoints(stats.renderedPoints)} / {formatCompactPoints(stats.totalPoints)} PTS
                </span>
                <span className="vp-telemetry-sep">|</span>
                <span>{formatBytes(stats.vramUsedBytes)}</span>
                <span className="vp-telemetry-sep">|</span>
                <span className="vp-telemetry-mode">{modeTag}</span>
              </div>
            );
          })()}

          {showControlsHint && !controlsHintDismissed && !showWelcome && (
            <div className="vp-controls-plain" aria-hidden="true">
              Drag orbit · Right-drag pan · Scroll zoom · Double-click pivot · F11 zen
            </div>
          )}

          {showWelcome && <WelcomeOverlay />}

          {zenMode && (
            <button
              type="button"
              className="vp-hud zen-exit-pill fui-reticle"
              onClick={() => setZenMode(false)}
              title="Exit Zen Mode (F11)"
            >
              <span>EXIT ZEN</span>
              <span className="ui-kbd">F11</span>
            </button>
          )}
        </div>
      </div>
      {!zenMode && <ViewStrip />}
    </div>
  );
};
