import type {
  Aabb3,
  CloudDisplaySettings,
  ColorRampId,
  GpuBackend,
  GpuCapabilityInfo,
  MeshBuffersResult,
  MeshShadingMode,
  MeshSummary,
  OctreeMeta,
  RenderSettings,
  RenderStats,
  TileBatchResult,
} from '@shared/ipc';
import { CadCamera, type StandardView } from '@engine/camera/cadCamera';
import { OctreeTileStreamer } from '@engine/scene/tileStreamer';
import { SharedVramBudget } from '@engine/scene/vramBudget';
import { FramePacer } from '@engine/framePacer';
import { startIdleLoop, wakeLoops } from '@engine/idleLoop';
import { FrameScheduler } from '@engine/frameScheduler';
import { yieldToEventLoop } from '@engine/yieldToEventLoop';
import { drawAxisTriad, drawColorBar, drawScaleBar, type ColorBarMeta } from '@engine/snapshotOverlays';
import { FlyKeyState } from '@engine/camera/flyKeys';
import {
  DEFAULT_GPU_TOOL_STATE,
  WebGpuComputePointRasterizer,
  type GpuToolOverlayState,
  type MeshDrawBatch,
  type MultiCloudDrawBatch,
  type WebGpuMeshHandle,
  type WebGpuTileHandle,
} from '@engine/webgpu/computeRasterizer';
import {
  WebGl2PointRenderer,
  type WebGl2MeshHandle,
  type WebGl2TileHandle,
} from '@engine/webgl2/webgl2PointRenderer';

type FetchTilesFn = (octreeId: number, nodeIds: number[]) => Promise<TileBatchResult>;
type FetchMeshBuffersFn = (meshId: number) => Promise<MeshBuffersResult>;

export interface SceneCloudLayer {
  entityId: string;
  octreeMeta: OctreeMeta;
  visible: boolean;
  transform: number[]; // 16-element row-major 4x4 matrix
  display: CloudDisplaySettings;
}

export interface SceneMeshLayer {
  entityId: string;
  meshId: number;
  meshVersion: number;
  meshSummary: MeshSummary;
  visible: boolean;
  transform: number[];
  shadingMode: MeshShadingMode;
  wireframe: boolean;
  colorRamp: ColorRampId;
  uniformColor: [number, number, number];
}

/** H-34: a polyline set (DXF / SHP), drawn by the mesh line pass in its vertices' colours. */
export interface SceneLineLayer {
  entityId: string;
  /** Engine-packed line geometry; a different object means new data to upload. */
  geometry: { vertices: Float32Array; lineIndices: Uint32Array; localBounds: Aabb3 };
  visible: boolean;
  transform: number[];
}

interface InternalLineState {
  layer: SceneLineLayer;
  handleGpu: WebGpuMeshHandle | null;
  handleGl: WebGl2MeshHandle | null;
}

interface InternalLayerState {
  layer: SceneCloudLayer;
  streamerGpu: OctreeTileStreamer<WebGpuTileHandle> | null;
  streamerGl: OctreeTileStreamer<WebGl2TileHandle> | null;
}

interface InternalMeshState {
  layer: SceneMeshLayer;
  handleGpu: WebGpuMeshHandle | null;
  handleGl: WebGl2MeshHandle | null;
  scalarMin: number;
  scalarMax: number;
  uploadingVersion: number;
}

export interface HighResSnapshotOptions {
  scale: 1 | 2 | 4;
  transparentBg: boolean;
  showScaleBar: boolean;
  showTriad: boolean;
  showColorBar: boolean;
  colorBarMeta?: ColorBarMeta | null;
}

/** BL-097: on a thin cloud the pointer is often between two points; zooming takes the nearest one this close. */
const ZOOM_REACH_PX = 8;
/** The view counts as moving until it has been still for this long. */
const MOTION_END_MS = 150;
/** A graphics card slows down after about two seconds without work (measured on an RTX 3050). */
const GPU_ASLEEP_MS = 1500;
/** How long the current picture is drawn again to bring it back to full speed. */
const GPU_WAKE_MS = 150;

/** Phase 8.7: one frame of a flythrough video. */
export interface FilmFrameOptions {
  camera: CadCamera;
  width: number;
  height: number;
  /** Longest wait for the detail this frame needs (ms). */
  settleMs: number;
  /** Checked while waiting: true ends the wait. */
  stopped?: () => boolean;
  showTriad?: boolean;
  colorBar?: ColorBarMeta | null;
}

/**
 * Multi-Cloud 3D CAD Viewport Engine managing camera interaction, simultaneous out-of-core
 * LOD streaming across N clouds, WebGPU Compute HQS+EDL rasterization, and WebGL 2 fallback.
 */
export class ViewportEngine {
  readonly camera = new CadCamera();
  readonly info: GpuCapabilityInfo;

  private readonly canvas: HTMLCanvasElement;
  private readonly webgpu: WebGpuComputePointRasterizer | null;
  private readonly webgl2: WebGl2PointRenderer | null;
  private readonly fetchBatch: FetchTilesFn;

  private readonly layers = new Map<string, InternalLayerState>();
  private readonly meshLayers = new Map<string, InternalMeshState>();
  private readonly lineLayers = new Map<string, InternalLineState>();
  private settings: RenderSettings;
  private toolOverlay: GpuToolOverlayState = { ...DEFAULT_GPU_TOOL_STATE };
  private maxVramBytes: number;
  /** H-19: one VRAM budget for every cloud's tiles. */
  private readonly vramBudget: SharedVramBudget;
  /** H-19: render on demand. */
  private readonly scheduler = new FrameScheduler();
  private readonly frameSig = new Float64Array(19);
  private readonly pacer = new FramePacer();
  private lastMotionTs = -Infinity;
  /** Share of the point budget the picture on screen was drawn with. */
  private shownDetail = 1;
  /** When the GPU last got a frame, and until when it is being woken up. */
  private lastFrameAt = -Infinity;
  private wakeUntil = -Infinity;
  private leftDragDisabled = false;
  /** The item that is being dragged and its place on screen, which the store does not know yet. */
  private dragged: { entityId: string; transform: number[] } | null = null;
  private filming = false;
  private filmCanvas: HTMLCanvasElement | null = null;

  private stopLoop: () => void = () => {};
  private disposed = false;
  private lastFrameTs = performance.now();
  private fpsAccumFrames = 0;
  private fpsAccumSec = 0;
  private smoothedFps = 60;
  private smoothedFrameMs = 16.6;
  private lastStats: RenderStats;
  /**
   * 11.0 review U-02: called after every rendered frame, so the HUD follows what is on screen even
   * when the page's timers are throttled (a background window still renders on demand).
   */
  onFrameStats: ((stats: RenderStats) => void) | null = null;

  /** H-20: called once when the GPU device is lost; the owner disposes and re-creates the engine. */
  onDeviceLost: ((reason: string) => void) | null = null;

  private dragMode: 'none' | 'orbit' | 'pan' = 'none';
  /** 10.12 P2-7: at most one in-flight depth read for cursor zoom, and when the last one started. */
  private zoomDepthInFlight = false;
  private zoomDepthSampledAt = -Infinity;
  private lastMouseX = 0;
  private lastMouseY = 0;
  private readonly flyKeys = new FlyKeyState();

  private constructor(
    canvas: HTMLCanvasElement,
    webgpu: WebGpuComputePointRasterizer | null,
    webgl2: WebGl2PointRenderer | null,
    fetchBatch: FetchTilesFn,
    settings: RenderSettings,
    maxVramBytes: number
  ) {
    this.canvas = canvas;
    this.webgpu = webgpu;
    this.webgl2 = webgl2;
    this.fetchBatch = fetchBatch;
    this.settings = { ...settings };
    this.maxVramBytes = maxVramBytes;
    this.vramBudget = new SharedVramBudget(maxVramBytes);

    this.info = webgpu?.info ?? webgl2?.info ?? {
      backend: 'none',
      vendor: 'None',
      architecture: 'Unavailable',
      description: 'No WebGPU or WebGL 2 available',
      maxBufferSize: 0,
      maxStorageBufferBindingSize: 0,
      supportsSubgroups: false,
      supportsShaderF16: false,
    };

    this.lastStats = {
      fps: 0,
      frameTimeMs: 0,
      renderedPoints: 0,
      totalPoints: 0,
      visibleNodes: 0,
      residentNodes: 0,
      totalNodes: 0,
      visibleClouds: 0,
      vramUsedBytes: 0,
      vramBudgetBytes: maxVramBytes,
      backend: this.info.backend,
      rasterizerMode: this.info.backend === 'webgpu' ? settings.rasterizerMode : 'webgl2',
    };

    if (this.webgpu) {
      this.webgpu.onDeviceLost = (reason) => {
        if (this.disposed) return;
        this.stopLoop();
        this.onDeviceLost?.(reason);
      };
    }

    this.attachInputListeners();
    this.stopLoop = startIdleLoop((now) => this.pacedTick(now));
    this.scheduler.onInvalidate = wakeLoops;
  }

  static async create(
    canvas: HTMLCanvasElement,
    preferredBackend: GpuBackend,
    fetchBatch: FetchTilesFn,
    settings: RenderSettings,
    maxVramBytes: number
  ): Promise<ViewportEngine> {
    let webgpu: WebGpuComputePointRasterizer | null = null;
    let webgl2: WebGl2PointRenderer | null = null;

    if (preferredBackend === 'webgpu') {
      try {
        webgpu = await WebGpuComputePointRasterizer.create(canvas);
      } catch (err) {
        console.warn('[ViewportEngine] WebGPU init failed, falling back to WebGL 2:', err);
      }
    }
    if (!webgpu) {
      webgl2 = WebGl2PointRenderer.create(canvas);
    }

    return new ViewportEngine(canvas, webgpu, webgl2, fetchBatch, settings, maxVramBytes);
  }

  /** Reconciles the GPU layer streamers against the current Zustand Scene Tree DB. */
  syncSceneLayers(nextLayers: readonly SceneCloudLayer[]): void {
    const keepIds = new Set<string>();
    this.scheduler.invalidate();
    const onTiles = () => this.scheduler.invalidate();

    for (const next of nextLayers) {
      const l = this.asShown(next);
      keepIds.add(l.entityId);
      const existing = this.layers.get(l.entityId);
      if (existing && existing.layer.octreeMeta.octreeId === l.octreeMeta.octreeId) {
        existing.layer = l;
      } else {
        if (existing) {
          existing.streamerGpu?.dispose();
          existing.streamerGl?.dispose();
        }
        const streamerGpu = this.webgpu
          ? new OctreeTileStreamer(l.octreeMeta, this.webgpu, this.fetchBatch, this.vramBudget)
          : null;
        const streamerGl = this.webgl2
          ? new OctreeTileStreamer(l.octreeMeta, this.webgl2, this.fetchBatch, this.vramBudget)
          : null;
        if (streamerGpu) streamerGpu.onTilesArrived = onTiles;
        if (streamerGl) streamerGl.onTilesArrived = onTiles;
        this.layers.set(l.entityId, { layer: l, streamerGpu, streamerGl });
      }
    }

    for (const [id, state] of this.layers.entries()) {
      if (!keepIds.has(id)) {
        state.streamerGpu?.dispose();
        state.streamerGl?.dispose();
        this.layers.delete(id);
      }
    }
  }

  /** Reconciles visible Triangle Mesh GPU buffers against the Zustand Scene Tree DB. */
  syncMeshLayers(nextLayers: readonly SceneMeshLayer[], fetchMesh: FetchMeshBuffersFn): void {
    const keepIds = new Set<string>();
    this.scheduler.invalidate();
    for (const next of nextLayers) {
      const l = this.asShown(next);
      keepIds.add(l.entityId);
      const existing = this.meshLayers.get(l.entityId);
      if (
        existing &&
        existing.layer.meshId === l.meshId &&
        existing.uploadingVersion === l.meshVersion
      ) {
        existing.layer = l;
        continue;
      }
      if (existing) {
        if (existing.handleGpu) this.webgpu?.destroyMesh(existing.handleGpu);
        if (existing.handleGl) this.webgl2?.destroyMesh(existing.handleGl);
      }
      const st: InternalMeshState = {
        layer: l,
        handleGpu: null,
        handleGl: null,
        scalarMin: l.meshSummary.localBounds.minZ,
        scalarMax: Math.max(l.meshSummary.localBounds.maxZ, l.meshSummary.localBounds.minZ + 1e-4),
        uploadingVersion: l.meshVersion,
      };
      this.meshLayers.set(l.entityId, st);

      const expectedVer = l.meshVersion;
      void fetchMesh(l.meshId)
        .then((bufs) => {
          if (this.disposed) return;
          const cur = this.meshLayers.get(l.entityId);
          if (!cur || cur.uploadingVersion !== expectedVer || cur.layer.meshId !== l.meshId) return;
          cur.scalarMin = bufs.scalarMin;
          cur.scalarMax = bufs.scalarMax > bufs.scalarMin ? bufs.scalarMax : bufs.scalarMin + 1e-4;
          if (this.webgpu) {
            cur.handleGpu = this.webgpu.uploadMesh(bufs.vertices, bufs.indices);
          } else if (this.webgl2) {
            cur.handleGl = this.webgl2.uploadMesh(bufs.vertices, bufs.indices);
          }
          this.scheduler.invalidate();
        })
        .catch((err) => {
          console.error('[ViewportEngine] Mesh GPU upload failed:', err);
        });
    }

    for (const [id, st] of this.meshLayers.entries()) {
      if (!keepIds.has(id)) {
        if (st.handleGpu) this.webgpu?.destroyMesh(st.handleGpu);
        if (st.handleGl) this.webgl2?.destroyMesh(st.handleGl);
        this.meshLayers.delete(id);
      }
    }
  }

  /**
   * Shows an item at another place (its display matrix) while it is being dragged. The scene store
   * learns the new place when the drag ends: a store change per mouse move redraws every panel.
   * Until `dropLayer`, the `sync…Layers` calls that other changes cause leave the item there.
   */
  moveLayer(entityId: string, transform: number[]): void {
    this.dragged = { entityId, transform };
    this.placeLayer(entityId, transform);
  }

  /** The drag is over: the item is at `transform` (null: it is gone) and follows the store again. */
  dropLayer(entityId: string, transform: number[] | null): void {
    this.dragged = null;
    if (transform) this.placeLayer(entityId, transform);
  }

  private asShown<L extends { entityId: string; transform: number[] }>(l: L): L {
    return this.dragged?.entityId === l.entityId ? { ...l, transform: this.dragged.transform } : l;
  }

  private placeLayer(entityId: string, transform: number[]): void {
    const cloud = this.layers.get(entityId);
    if (cloud) cloud.layer = { ...cloud.layer, transform };
    const mesh = this.meshLayers.get(entityId);
    if (mesh) mesh.layer = { ...mesh.layer, transform };
    const lines = this.lineLayers.get(entityId);
    if (lines) lines.layer = { ...lines.layer, transform };
    this.scheduler.invalidate();
  }

  /** H-34: reconciles polyline layers; geometry is uploaded once per new geometry object. */
  syncLineLayers(nextLayers: readonly SceneLineLayer[]): void {
    const keepIds = new Set<string>();
    this.scheduler.invalidate();
    for (const next of nextLayers) {
      const l = this.asShown(next);
      keepIds.add(l.entityId);
      const existing = this.lineLayers.get(l.entityId);
      if (existing && existing.layer.geometry === l.geometry) {
        existing.layer = l;
        continue;
      }
      if (existing) this.destroyLineHandles(existing);
      const g = l.geometry;
      const empty = new Uint32Array(0);
      this.lineLayers.set(l.entityId, {
        layer: l,
        handleGpu: this.webgpu ? this.webgpu.uploadMesh(g.vertices, empty, g.lineIndices) : null,
        handleGl: !this.webgpu && this.webgl2 ? this.webgl2.uploadMesh(g.vertices, empty, g.lineIndices) : null,
      });
    }
    for (const [id, st] of this.lineLayers.entries()) {
      if (keepIds.has(id)) continue;
      this.destroyLineHandles(st);
      this.lineLayers.delete(id);
    }
  }

  private destroyLineHandles(st: InternalLineState): void {
    if (st.handleGpu) this.webgpu?.destroyMesh(st.handleGpu);
    if (st.handleGl) this.webgl2?.destroyMesh(st.handleGl);
    st.handleGpu = null;
    st.handleGl = null;
  }

  /** Draw batches for every visible mesh and polyline layer whose `handle` exists on this backend. */
  private meshBatchesFor<H>(
    handleOf: (s: { handleGpu: WebGpuMeshHandle | null; handleGl: WebGl2MeshHandle | null }) => H | null
  ): MeshDrawBatch<H>[] {
    const out: MeshDrawBatch<H>[] = [];
    for (const ms of this.meshLayers.values()) {
      const handle = handleOf(ms);
      if (!ms.layer.visible || !handle) continue;
      out.push({
        handle,
        modelMatrixRowMajor: ms.layer.transform,
        shadingMode: ms.layer.shadingMode,
        wireframe: ms.layer.wireframe,
        colorRamp: ms.layer.colorRamp,
        scalarMin: ms.scalarMin,
        scalarMax: ms.scalarMax,
        uniformColor: ms.layer.uniformColor,
      });
    }
    for (const ls of this.lineLayers.values()) {
      const handle = handleOf(ls);
      if (!ls.layer.visible || !handle) continue;
      const b = ls.layer.geometry.localBounds;
      out.push({
        handle,
        modelMatrixRowMajor: ls.layer.transform,
        shadingMode: 'flat',
        wireframe: false,
        colorRamp: 'turbo',
        scalarMin: b.minZ,
        scalarMax: b.maxZ,
        uniformColor: [1, 1, 1],
        lineColor: 'vertex',
      });
    }
    return out;
  }

  /** Points one of `clouds` visible clouds may draw in a frame. */
  private pointBudgetFor(clouds: number, detail = 1): number {
    return Math.max(200_000, Math.floor((this.settings.pointBudget * detail) / Math.max(clouds, 1)));
  }

  updateSettings(next: Partial<RenderSettings>): void {
    this.settings = { ...this.settings, ...next };
    this.scheduler.invalidate();
  }

  updateToolOverlay(next: GpuToolOverlayState): void {
    this.toolOverlay = next;
    this.scheduler.invalidate();
  }

  /** Asks for a new frame on the next animation tick (render on demand, H-19). */
  requestRender(): void {
    this.scheduler.invalidate();
  }

  /** Frames rendered / skipped by render-on-demand (tests, HUD). */
  getFrameSchedulerStats(): { rendered: number; skipped: number; reasons: { invalidated: number; viewChanged: number; continuous: number } } {
    return { rendered: this.scheduler.renderedFrames, skipped: this.scheduler.skippedFrames, reasons: { ...this.scheduler.reasons } };
  }

  setLeftDragDisabled(disabled: boolean): void {
    this.leftDragDisabled = disabled;
    if (disabled && this.dragMode === 'orbit') {
      this.dragMode = 'none';
    }
  }

  isDepthZeroToOne(): boolean {
    return this.info.backend === 'webgpu';
  }

  getCanvasCssSize(): { width: number; height: number } {
    return {
      width: Math.max(1, this.canvas.clientWidth),
      height: Math.max(1, this.canvas.clientHeight),
    };
  }

  /**
   * Uses GPU depth buffer readback (when available on WebGPU) to compute the exact ray distance t
   * under the cursor for foreground-disambiguated octree ray-cone picking.
   */
  async sampleDepthHintT(cssX: number, cssY: number, reachPx = 0): Promise<number | null> {
    if (!this.webgpu) return null;
    const ndcZ = await this.webgpu.sampleDepthNdcAtCssPixel(cssX, cssY, reachPx);
    if (ndcZ === null) return null;
    const { near, far } = this.camera.getClipPlanes();
    if (this.camera.projection === 'orthographic') {
      return near + ndcZ * (far - near);
    }
    const linZ = (near * far) / Math.max(far - ndcZ * (far - near), 1e-5);
    const w = Math.max(1, this.canvas.clientWidth);
    const h = Math.max(1, this.canvas.clientHeight);
    const ndcX = (cssX / w) * 2 - 1;
    const ndcY = 1 - (cssY / h) * 2;
    const tanHalf = Math.tan(((this.camera.fovDeg * Math.PI) / 180) * 0.5);
    const aspect = w / h;
    const vx = ndcX * tanHalf * aspect;
    const vy = ndcY * tanHalf;
    // Ray distance t = linZ * sqrt(1 + vx^2 + vy^2)
    return linZ * Math.sqrt(1 + vx * vx + vy * vy);
  }

  /** Draws the visible scene as `camera` sees it, with the tiles that are loaded now. */
  private async renderSceneRgba(
    camera: CadCamera,
    width: number,
    height: number,
    transparentBg: boolean
  ): Promise<Uint8ClampedArray> {
    const activeStates: InternalLayerState[] = [];
    for (const st of this.layers.values()) {
      if (st.layer.visible) activeStates.push(st);
    }
    const perCloudPointBudget = this.pointBudgetFor(activeStates.length);

    if (this.webgpu) {
      const batches: MultiCloudDrawBatch<WebGpuTileHandle>[] = [];
      for (const st of activeStates) {
        if (!st.streamerGpu) continue;
        const trav = st.streamerGpu.selectVisibleTiles(
          camera, width, height, true, perCloudPointBudget, 0, st.layer.transform
        );
        const meta = st.layer.octreeMeta;
        batches.push({
          tiles: trav.visibleTiles,
          modelMatrixRowMajor: st.layer.transform,
          display: st.layer.display,
          scalarMin: meta.scalarMin,
          scalarMax: meta.scalarMax,
        });
      }
      const meshBatches = this.meshBatchesFor((m) => m.handleGpu);
      return this.webgpu.renderHighResRgba(
        camera, batches, this.settings, this.toolOverlay, width, height, transparentBg, meshBatches
      );
    }
    if (this.webgl2) {
      const batches: MultiCloudDrawBatch<WebGl2TileHandle>[] = [];
      for (const st of activeStates) {
        if (!st.streamerGl) continue;
        const trav = st.streamerGl.selectVisibleTiles(
          camera, width, height, false, perCloudPointBudget, 0, st.layer.transform
        );
        const meta = st.layer.octreeMeta;
        batches.push({
          tiles: trav.visibleTiles,
          modelMatrixRowMajor: st.layer.transform,
          display: st.layer.display,
          scalarMin: meta.scalarMin,
          scalarMax: meta.scalarMax,
        });
      }
      const meshBatches = this.meshBatchesFor((m) => m.handleGl);
      return this.webgl2.renderHighResRgba(
        camera, batches, this.settings, this.toolOverlay, width, height, transparentBg, meshBatches
      );
    }
    throw new Error('No active GPU renderer available for snapshot export');
  }

  /**
   * Phase 8.7: while a video is being made, the on-screen view is drawn only on request
   * (`renderFrameNow`), so it does not compete with the video for tiles and GPU memory.
   */
  setFilming(on: boolean): void {
    this.filming = on;
    if (!on) this.scheduler.invalidate();
  }

  /**
   * Phase 8.7: one frame of a video (or a small preview picture) as `camera` sees it. Unlike a
   * snapshot, it first loads the detail this frame needs, for at most `settleMs`.
   * `complete` is false when some of that detail is missing (time or GPU memory ran out).
   * The canvas is reused by the next call with the same size.
   */
  async renderFilmFrame(opts: FilmFrameOptions): Promise<{ canvas: HTMLCanvasElement; complete: boolean }> {
    const { camera, width, height } = opts;
    const complete = await this.loadTilesFor(camera, width, height, opts.settleMs, opts.stopped);
    if (this.disposed) throw new Error('The 3D view was restarted');
    const rgba = await this.renderSceneRgba(camera, width, height, false);
    this.scheduler.invalidate(); // the GPU depth buffer now belongs to this frame, not to the screen

    if (!this.filmCanvas || this.filmCanvas.width !== width || this.filmCanvas.height !== height) {
      this.filmCanvas = document.createElement('canvas');
      this.filmCanvas.width = width;
      this.filmCanvas.height = height;
    }
    const ctx = this.filmCanvas.getContext('2d', { alpha: false, willReadFrequently: true });
    if (!ctx) throw new Error('Failed to create 2D composition canvas');
    ctx.putImageData(new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, width, height), 0, 0);
    const s = height / 720;
    if (opts.showTriad) drawAxisTriad(ctx, camera, width, height, s);
    if (opts.colorBar) drawColorBar(ctx, opts.colorBar, width, height, s);
    return { canvas: this.filmCanvas, complete };
  }

  /** Loads the tiles `camera` needs at this size; false when some are still missing at the end. */
  private async loadTilesFor(
    camera: CadCamera,
    width: number,
    height: number,
    maxMs: number,
    stopped?: () => boolean
  ): Promise<boolean> {
    const until = performance.now() + maxMs;
    let idleRounds = 0;
    for (;;) {
      if (this.disposed || stopped?.()) return false;
      this.vramBudget.beginFrame();
      const visible = [...this.layers.values()].filter((st) => st.layer.visible);
      const budget = this.pointBudgetFor(visible.length);
      let missing = 0;
      const loading: Promise<void>[] = [];
      for (const st of visible) {
        const streamer: OctreeTileStreamer<unknown> | null = st.streamerGpu ?? st.streamerGl;
        if (!streamer) continue;
        const trav = streamer.selectVisibleTiles(camera, width, height, this.isDepthZeroToOne(), budget, 24, st.layer.transform);
        const wanted = trav.missingNodeIds.filter((id) => (st.layer.octreeMeta.nodes[id]?.pointCount ?? 0) > 0);
        missing += wanted.length;
        if (wanted.length > 0) streamer.requestTiles(wanted);
        if (streamer.inflightBatchCount > 0) loading.push(streamer.nextBatchDone());
      }
      if (missing === 0 && loading.length === 0) return true;
      const left = until - performance.now();
      if (left <= 0) return false;
      const before = this.tilesUploadedTotal();
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([...loading, new Promise<void>((r) => (timer = setTimeout(r, Math.min(left, 1000))))]);
      clearTimeout(timer);
      // Tiles that arrive but find no room (or cannot be read) would be asked for again forever.
      idleRounds = this.tilesUploadedTotal() > before || loading.length === 0 ? 0 : idleRounds + 1;
      if (missing > 0 && idleRounds >= 6) return false;
    }
  }

  /**
   * Renders a crisp 1x/2x/4x offscreen snapshot (with optional transparent background) and composites
   * optional Scale Bar, Compass/Axis Triad, and Scalar Color Bar onto PNG bytes.
   */
  async captureHighResSnapshot(opts: HighResSnapshotOptions): Promise<{
    pngBytes: Uint8Array;
    width: number;
    height: number;
  }> {
    const baseW = Math.max(1, this.canvas.clientWidth);
    const baseH = Math.max(1, this.canvas.clientHeight);
    const maxDim = 7680;
    const scaleClamped = Math.min(opts.scale, maxDim / Math.max(baseW, baseH));
    const width = Math.max(1, Math.round(baseW * scaleClamped));
    const height = Math.max(1, Math.round(baseH * scaleClamped));

    const rgba = await this.renderSceneRgba(this.camera, width, height, opts.transparentBg);

    const outCanvas = document.createElement('canvas');
    outCanvas.width = width;
    outCanvas.height = height;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) throw new Error('Failed to create 2D composition canvas');

    const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
    ctx.putImageData(imgData, 0, 0);

    const s = width / Math.max(1, baseW);

    // 10.12 P2-7: exact in orthographic only, so perspective snapshots leave it out.
    const worldPerPx = opts.showScaleBar ? this.camera.worldPerPixel(height) : null;
    if (worldPerPx !== null) drawScaleBar(ctx, worldPerPx, height, s);
    if (opts.showTriad) drawAxisTriad(ctx, this.camera, width, height, s);
    if (opts.showColorBar && opts.colorBarMeta) drawColorBar(ctx, opts.colorBarMeta, width, height, s);

    const blob = await new Promise<Blob | null>((resolve) => outCanvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('Failed to encode PNG snapshot');
    const ab = await blob.arrayBuffer();
    return { pngBytes: new Uint8Array(ab), width, height };
  }

  setVramBudget(bytes: number): void {
    this.maxVramBytes = bytes;
    this.vramBudget.setLimit(bytes);
    this.scheduler.invalidate();
  }

  setStandardView(view: StandardView): void {
    this.camera.setStandardView(view);
    this.requestRender();
  }

  fitToBounds(bounds: Aabb3): void {
    if (bounds.valid) {
      this.camera.fitToBounds(bounds);
      this.requestRender();
    }
  }

  fitToEntities(entityIds?: readonly string[]): void {
    const union: Aabb3 = {
      minX: Infinity, minY: Infinity, minZ: Infinity,
      maxX: -Infinity, maxY: -Infinity, maxZ: -Infinity,
      valid: false,
    };

    const filterSet = entityIds && entityIds.length > 0 ? new Set(entityIds) : null;
    for (const [id, st] of this.layers.entries()) {
      if (filterSet && !filterSet.has(id)) continue;
      if (!filterSet && !st.layer.visible) continue;
      const b = st.layer.octreeMeta.localBounds;
      if (!b.valid) continue;

      // Transform 8 AABB corners by layer model matrix so transformed clouds fit accurately!
      const m = st.layer.transform;
      const xs = [b.minX, b.maxX];
      const ys = [b.minY, b.maxY];
      const zs = [b.minZ, b.maxZ];
      for (const x of xs) {
        for (const y of ys) {
          for (const z of zs) {
            const tx = m[0] * x + m[1] * y + m[2] * z + m[3];
            const ty = m[4] * x + m[5] * y + m[6] * z + m[7];
            const tz = m[8] * x + m[9] * y + m[10] * z + m[11];
            if (tx < union.minX) union.minX = tx;
            if (ty < union.minY) union.minY = ty;
            if (tz < union.minZ) union.minZ = tz;
            if (tx > union.maxX) union.maxX = tx;
            if (ty > union.maxY) union.maxY = ty;
            if (tz > union.maxZ) union.maxZ = tz;
            union.valid = true;
          }
        }
      }
    }

    const boxed: Array<{ id: string; visible: boolean; bounds: Aabb3; transform: number[] }> = [];
    for (const [id, ms] of this.meshLayers.entries()) {
      boxed.push({ id, visible: ms.layer.visible, bounds: ms.layer.meshSummary.localBounds, transform: ms.layer.transform });
    }
    for (const [id, ls] of this.lineLayers.entries()) {
      boxed.push({ id, visible: ls.layer.visible, bounds: ls.layer.geometry.localBounds, transform: ls.layer.transform });
    }
    for (const ms of boxed) {
      const id = ms.id;
      if (filterSet && !filterSet.has(id)) continue;
      if (!filterSet && !ms.visible) continue;
      const b = ms.bounds;
      if (!b.valid) continue;
      const m = ms.transform;
      for (const x of [b.minX, b.maxX]) {
        for (const y of [b.minY, b.maxY]) {
          for (const z of [b.minZ, b.maxZ]) {
            const tx = m[0] * x + m[1] * y + m[2] * z + m[3];
            const ty = m[4] * x + m[5] * y + m[6] * z + m[7];
            const tz = m[8] * x + m[9] * y + m[10] * z + m[11];
            if (tx < union.minX) union.minX = tx;
            if (ty < union.minY) union.minY = ty;
            if (tz < union.minZ) union.minZ = tz;
            if (tx > union.maxX) union.maxX = tx;
            if (ty > union.maxY) union.maxY = ty;
            if (tz > union.maxZ) union.maxZ = tz;
            union.valid = true;
          }
        }
      }
    }

    if (union.valid) {
      this.camera.fitToBounds(union);
      this.requestRender();
    }
  }

  toggleProjection(): 'perspective' | 'orthographic' {
    this.camera.projection =
      this.camera.projection === 'perspective' ? 'orthographic' : 'perspective';
    this.requestRender();
    return this.camera.projection;
  }

  getStats(): RenderStats {
    return { ...this.lastStats };
  }

  /** BL-077: tiles uploaded so far by the streamers of the loaded layers (frame bench). */
  tilesUploadedTotal(): number {
    let n = 0;
    for (const st of this.layers.values()) n += st.streamerGpu?.uploadedTiles ?? st.streamerGl?.uploadedTiles ?? 0;
    return n;
  }

  /**
   * Resolves once the GPU has finished every submitted frame (BL-042 frame bench). WebGPU's
   * `onSubmittedWorkDone` lets other tasks run while it waits; WebGL 2's `finish` is synchronous,
   * so it also yields one task turn, or a bench loop would starve the tile fetch replies (BL-077
   * review: the WebGL 2 pan bench uploaded nothing).
   */
  async waitGpuIdle(): Promise<void> {
    if (this.webgpu) {
      await this.webgpu.waitIdle();
    } else {
      this.webgl2?.finish();
      await yieldToEventLoop();
    }
  }

  /** Test hook (smoke): simulates a GPU device loss. */
  simulateDeviceLoss(): void {
    this.webgpu?.simulateDeviceLoss();
  }

  getLastGpuError(): string | null {
    return this.webgpu?.lastGpuError ?? null;
  }

  renderFrameNow(): void {
    if (this.disposed) return;
    this.tickFrame(performance.now());
  }

  private readonly onMouseDown = (e: MouseEvent) => {
    this.lastMouseX = e.clientX;
    this.lastMouseY = e.clientY;
    if (e.button === 0 && !e.shiftKey) {
      if (this.leftDragDisabled) return;
      this.dragMode = 'orbit';
    } else if (e.button === 1 || e.button === 2 || (e.button === 0 && e.shiftKey)) {
      this.dragMode = 'pan';
    }
  };

  /**
   * The pointer moves over a resting view: a drag or a zoom is likely next, so wake the GPU now
   * instead of during the first frames of the movement.
   */
  private readonly onPointerNear = () => {
    const now = performance.now();
    if (this.layers.size + this.meshLayers.size === 0 || now - this.lastFrameAt < GPU_ASLEEP_MS) return;
    this.wakeUntil = now + GPU_WAKE_MS;
  };

  private readonly onMouseMove = (e: MouseEvent) => {
    if (this.dragMode === 'none') return;
    if (e.buttons === 0) {
      // Released where the window could not see it (another window came to the front).
      this.dragMode = 'none';
      return;
    }
    const dx = e.clientX - this.lastMouseX;
    const dy = e.clientY - this.lastMouseY;
    this.lastMouseX = e.clientX;
    this.lastMouseY = e.clientY;

    if (this.dragMode === 'orbit') {
      this.camera.orbit(dx, dy);
    } else if (this.dragMode === 'pan') {
      this.camera.pan(dx, dy, this.canvas.clientHeight);
    }
  };

  private readonly onMouseUp = () => {
    this.dragMode = 'none';
  };

  private readonly onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const ndcX = ((e.clientX - rect.left) / w) * 2 - 1;
    const ndcY = 1 - ((e.clientY - rect.top) / h) * 2;
    this.camera.dollyAtCursor(e.deltaY, ndcX, ndcY, w / h);
    this.refreshZoomDepth(e.clientX - rect.left, e.clientY - rect.top);
  };

  /**
   * 10.12 P2-7: re-anchors the zoom pivot on the geometry under the cursor (GPU depth read,
   * WebGPU only; WebGL 2 keeps the push-through fallback). Throttled to one read per 250 ms while
   * the wheel turns. The read is a frame or two late, so the depth is corrected for how far the
   * eye moved along the view axis since, and dropped if the view turned.
   */
  private refreshZoomDepth(cssX: number, cssY: number): void {
    if (this.camera.projection !== 'perspective' || this.zoomDepthInFlight) return;
    const now = performance.now();
    if (now - this.zoomDepthSampledAt < 250) return;
    this.zoomDepthInFlight = true;
    this.zoomDepthSampledAt = now;
    const before = this.camera.getBasis();
    void this.sampleDepthHintT(cssX, cssY, ZOOM_REACH_PX)
      .then((t) => {
        if (t === null || this.dragMode !== 'none' || this.camera.projection !== 'perspective') return;
        const after = this.camera.getBasis();
        const turned =
          before.forward[0] * after.forward[0] +
            before.forward[1] * after.forward[1] +
            before.forward[2] * after.forward[2] <
          0.99999;
        if (turned) return;
        const w = Math.max(1, this.canvas.clientWidth);
        const h = Math.max(1, this.canvas.clientHeight);
        const tanHalf = Math.tan(((this.camera.fovDeg * Math.PI) / 180) * 0.5);
        const vx = ((cssX / w) * 2 - 1) * tanHalf * (w / h);
        const vy = (1 - (cssY / h) * 2) * tanHalf;
        const depthThen = t / Math.sqrt(1 + vx * vx + vy * vy);
        const moved =
          (after.eye[0] - before.eye[0]) * after.forward[0] +
          (after.eye[1] - before.eye[1]) * after.forward[1] +
          (after.eye[2] - before.eye[2]) * after.forward[2];
        const depthNow = depthThen - moved;
        const { near } = this.camera.getClipPlanes();
        if (depthNow > near * 2) this.camera.setPivotDepthPreserveEye(depthNow);
      })
      .catch(() => undefined)
      .finally(() => {
        this.zoomDepthInFlight = false;
      });
  }

  private readonly onContextMenu = (e: MouseEvent) => {
    e.preventDefault();
  };

  // 10.8 review #1: ViewportEngine tracks ONLY continuous WASD/QE fly keys.
  // One-shot camera/app shortcuts (F, P, 1–6) are owned solely by src/ui/shortcuts.ts.
  private readonly onKeyDown = (e: KeyboardEvent) => this.flyKeys.keyDown(e);
  private readonly onKeyUp = (e: KeyboardEvent) => this.flyKeys.keyUp(e);
  private readonly onWindowBlur = () => this.flyKeys.clear();
  private readonly onVisibilityChange = () => {
    if (document.visibilityState === 'hidden') this.flyKeys.clear();
  };

  /** 10.12 P2-9: the transform gizmo owns G/R/S, so fly keys are off while it is active. */
  setFlyKeysEnabled(enabled: boolean): void {
    this.flyKeys.setEnabled(enabled);
  }

  private attachInputListeners(): void {
    this.canvas.addEventListener('mousemove', this.onPointerNear, { passive: true });
    this.canvas.addEventListener('mousedown', this.onMouseDown);
    window.addEventListener('mousemove', this.onMouseMove);
    window.addEventListener('mouseup', this.onMouseUp);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    this.canvas.addEventListener('contextmenu', this.onContextMenu);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onWindowBlur);
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', this.onVisibilityChange);
  }

  private detachInputListeners(): void {
    this.canvas.removeEventListener('mousemove', this.onPointerNear);
    this.canvas.removeEventListener('mousedown', this.onMouseDown);
    window.removeEventListener('mousemove', this.onMouseMove);
    window.removeEventListener('mouseup', this.onMouseUp);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.canvas.removeEventListener('contextmenu', this.onContextMenu);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onWindowBlur);
    if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', this.onVisibilityChange);
  }

  /** One animation tick as the rAF loop runs it (tests / smoke drive it in a hidden window). */
  pumpScheduledFrame(): boolean {
    return this.disposed ? false : this.scheduledTick(performance.now());
  }

  /**
   * The tick on screen: `scheduledTick`, but never more frames than the GPU can take, and with fewer
   * points while the view moves if the GPU is behind (see FramePacer). Once the view rests, a
   * picture that was drawn with fewer points is drawn again in full. Returns whether there was
   * something to do.
   */
  private pacedTick(now: number): boolean {
    if (this.disposed) return false;
    if (this.pacer.busy(now)) return true;
    if (now < this.wakeUntil && now - this.lastMotionTs > MOTION_END_MS && !this.filming) {
      // Not a new picture: the counters and the IDLE display stay as they are.
      this.scheduler.invalidate();
      if (this.scheduledTick(now, true)) this.scheduler.renderedFrames -= 1;
      return true;
    }
    if (this.shownDetail < 1 && now - this.lastMotionTs > MOTION_END_MS) this.scheduler.invalidate();
    return this.scheduledTick(now, true);
  }

  /** Renders only if the view changed or something invalidated it (H-19); returns whether it did. */
  private scheduledTick(now: number, paced = false): boolean {
    if (this.filming) {
      this.lastFrameTs = now;
      return false;
    }
    // H-19: the camera and viewport size form the frame signature; anything else invalidates.
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    const vp = this.camera.getViewProjectionMatrix(Math.max(w, 1) / Math.max(h, 1), this.isDepthZeroToOne());
    this.frameSig.set(vp, 0);
    this.frameSig[16] = w;
    this.frameSig[17] = h;
    this.frameSig[18] = window.devicePixelRatio || 1;
    if (this.scheduler.shouldRender(this.frameSig, this.flyKeys.active)) {
      if (this.scheduler.viewChanged || this.flyKeys.active) this.lastMotionTs = now;
      const moving = now - this.lastMotionTs <= MOTION_END_MS;
      this.tickFrame(now, paced && moving ? this.pacer.detail : 1);
      if (paced) this.pacer.submitted(performance.now(), this.frameDone());
      return true;
    }
    this.lastFrameTs = now;
    return false;
  }

  /** Resolves when the GPU has finished the frames sent so far, without blocking anything. */
  private frameDone(): Promise<void> {
    return this.webgpu?.waitIdle() ?? this.webgl2?.frameDone() ?? Promise.resolve();
  }

  private tickFrame(now: number, detail = 1): void {
    this.shownDetail = detail;
    this.lastFrameAt = now;
    const dtSec = Math.min(Math.max((now - this.lastFrameTs) / 1000, 0.0001), 0.1);
    this.lastFrameTs = now;

    if (this.flyKeys.active) {
      const { fwd, right, up, boost } = this.flyKeys.axes();
      const mult = boost * dtSec * 3.0;
      if (fwd !== 0 || right !== 0 || up !== 0) {
        this.camera.fly(fwd * mult, right * mult, up * mult);
      }
    }

    const tCpu0 = performance.now();
    const w = Math.max(1, this.canvas.clientWidth);
    const h = Math.max(1, this.canvas.clientHeight);

    let renderedPoints = 0;
    let totalPoints = 0;
    let visibleNodes = 0;
    let residentNodes = 0;
    let totalNodes = 0;
    let visibleClouds = 0;
    const vramUsed = this.vramBudget.usedBytes;
    this.vramBudget.beginFrame();

    const activeStates: InternalLayerState[] = [];
    for (const st of this.layers.values()) {
      residentNodes += st.streamerGpu?.residentNodeCount ?? st.streamerGl?.residentNodeCount ?? 0;
      if (st.layer.visible) {
        totalPoints += st.layer.octreeMeta.totalPoints;
        totalNodes += st.layer.octreeMeta.nodeCount;
        activeStates.push(st);
      }
    }
    visibleClouds = activeStates.length;

    const perCloudPointBudget = this.pointBudgetFor(activeStates.length, detail);

    if (this.webgpu) {
      const batches: MultiCloudDrawBatch<WebGpuTileHandle>[] = [];
      for (const st of activeStates) {
        if (!st.streamerGpu) continue;
        const trav = st.streamerGpu.selectVisibleTiles(
          this.camera,
          w,
          h,
          true,
          perCloudPointBudget,
          12,
          st.layer.transform
        );
        if (trav.missingNodeIds.length > 0) {
          st.streamerGpu.requestTiles(trav.missingNodeIds);
        }
        renderedPoints += trav.renderedPoints;
        visibleNodes += trav.visibleNodeCount;
        const meta = st.layer.octreeMeta;
        batches.push({
          tiles: trav.visibleTiles,
          modelMatrixRowMajor: st.layer.transform,
          display: st.layer.display,
          scalarMin: meta.scalarMin,
          scalarMax: meta.scalarMax,
        });
      }
      const meshBatches = this.meshBatchesFor((m) => m.handleGpu);
      this.webgpu.renderMultiCloud(this.camera, batches, this.settings, this.toolOverlay, meshBatches);
    } else if (this.webgl2) {
      const batches: MultiCloudDrawBatch<WebGl2TileHandle>[] = [];
      for (const st of activeStates) {
        if (!st.streamerGl) continue;
        const trav = st.streamerGl.selectVisibleTiles(
          this.camera,
          w,
          h,
          false,
          perCloudPointBudget,
          12,
          st.layer.transform
        );
        if (trav.missingNodeIds.length > 0) {
          st.streamerGl.requestTiles(trav.missingNodeIds);
        }
        renderedPoints += trav.renderedPoints;
        visibleNodes += trav.visibleNodeCount;
        const meta = st.layer.octreeMeta;
        batches.push({
          tiles: trav.visibleTiles,
          modelMatrixRowMajor: st.layer.transform,
          display: st.layer.display,
          scalarMin: meta.scalarMin,
          scalarMax: meta.scalarMax,
        });
      }
      const meshBatches = this.meshBatchesFor((m) => m.handleGl);
      this.webgl2.renderMultiCloud(this.camera, batches, this.settings, this.toolOverlay, meshBatches);
    }

    const cpuMs = performance.now() - tCpu0;
    this.fpsAccumFrames += 1;
    this.fpsAccumSec += dtSec;
    if (this.fpsAccumSec >= 0.35) {
      this.smoothedFps = Math.round(this.fpsAccumFrames / this.fpsAccumSec);
      this.smoothedFrameMs = (this.fpsAccumSec * 1000) / this.fpsAccumFrames;
      this.fpsAccumFrames = 0;
      this.fpsAccumSec = 0;
    }

    this.lastStats = {
      fps: this.smoothedFps,
      frameTimeMs: Math.max(this.smoothedFrameMs, cpuMs),
      renderedPoints,
      totalPoints,
      visibleNodes,
      residentNodes,
      totalNodes,
      visibleClouds,
      vramUsedBytes: vramUsed,
      vramBudgetBytes: this.maxVramBytes,
      backend: this.info.backend,
      rasterizerMode: this.info.backend === 'webgpu' ? this.settings.rasterizerMode : 'webgl2',
    };
    this.onFrameStats?.(this.lastStats);
  }

  dispose(): void {
    this.disposed = true;
    this.stopLoop();
    this.detachInputListeners();
    for (const st of this.layers.values()) {
      st.streamerGpu?.dispose();
      st.streamerGl?.dispose();
    }
    this.layers.clear();
    for (const ms of this.meshLayers.values()) {
      if (ms.handleGpu) this.webgpu?.destroyMesh(ms.handleGpu);
      if (ms.handleGl) this.webgl2?.destroyMesh(ms.handleGl);
    }
    this.meshLayers.clear();
    for (const ls of this.lineLayers.values()) this.destroyLineHandles(ls);
    this.lineLayers.clear();
    this.webgpu?.dispose();
    this.webgl2?.dispose();
  }
}
