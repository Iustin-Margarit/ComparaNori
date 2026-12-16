/**
 * BL-042 / H-16: GPU frame benchmark, run inside the real app (hidden smoke window):
 *   npm run smoke -- --gpu-bench=10000000,50000000
 * For each size: generate a synthetic cloud, build its octree, show only it, fit the camera,
 * let streaming settle, then time 40 orbit frames (encode + GPU completion, wall clock).
 *
 * BL-077: the settle phase renders on demand with pauses, so a laptop GPU drops to a low power
 * state (RTX 3050: P3, ~550 MHz) and the first timed frames used to run at ~30 ms until the driver
 * raised the clock. That ramp, not tile streaming, was the close-view P90 of H-29. Each view now
 * renders WARMUP_FRAMES frames back to back before timing, and reports how many of them missed
 * the 60 FPS budget (`warmupFramesOverBudget`: the cold-start cost a user sees after idling).
 * The `pan` view times frames that stream: the camera pans across the close view, and
 * `uploadFrames` counts the timed frames during which tiles were uploaded.
 */
import { getViewportEngine } from '@ui/actions/workspaceActions';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { summarizeFrameTimes } from '@ui/frameStats';

/** Frames rendered back to back before timing, so the GPU runs at its working clock. */
const WARMUP_FRAMES = 60;
const TIMED_ORBIT_FRAMES = 40;
const TIMED_PAN_FRAMES = 90;
/** Pan step per frame in CSS pixels (pan view). */
const PAN_STEP_PX = 25;

export interface GpuBenchRow {
  points: number;
  view: 'fit' | 'close' | 'pan';
  renderedPoints: number;
  visibleNodes: number;
  residentNodes: number;
  vramUsedMB: number;
  pointBudget: number;
  backend: string;
  rasterizerMode: string;
  edl: boolean;
  viewport: string;
  frameMsMedian: number;
  frameMsP90: number;
  frameMsMax: number;
  timedFrames: number;
  /** Warm-up frames over 16.6 ms (GPU clock ramp after the idle settle phase). */
  warmupFramesOverBudget: number;
  /** Timed frames during which at least one tile was uploaded. */
  uploadFrames: number;
  tilesUploaded: number;
  settleMs: number;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Hides every entity (each bench run shows one cloud). */
export function hideAllEntities(): void {
  for (const e of Object.values(useSceneStore.getState().entities)) {
    if (e.visible) useSceneStore.getState().toggleVisibility(e.id);
  }
}

/**
 * Times the fit, close and pan views of one point-cloud entity (shown alone). `points` labels the
 * rows. Used by the synthetic bench below and by the 9.2 stress run on a real file.
 */
export async function benchEntityViews(eid: string, points: number): Promise<GpuBenchRow[]> {
  const engine = getViewportEngine();
  if (!engine) throw new Error('GPU bench: no viewport engine');
  const rows: GpuBenchRow[] = [];
  for (const view of ['fit', 'close', 'pan'] as const) {
    engine.fitToEntities([eid]);
    if (view !== 'fit') engine.camera.distance *= 0.12;

    // Settle streaming: render on demand until nothing changes for 300 ms.
    const t0 = performance.now();
    let quiet = 0;
    while (quiet < 10 && performance.now() - t0 < 120_000) {
      quiet = engine.pumpScheduledFrame() ? 0 : quiet + 1;
      await engine.waitGpuIdle();
      await sleep(30);
    }
    const settleMs = performance.now() - t0;

    const wiggle = (i: number) => engine.camera.orbit(i % 2 ? -3 : 3, 0); // same tiles stay relevant
    const timeFrame = async (move: () => void) => {
      move();
      const up0 = engine.tilesUploadedTotal();
      const f0 = performance.now();
      engine.renderFrameNow();
      await engine.waitGpuIdle();
      return { ms: performance.now() - f0, uploads: engine.tilesUploadedTotal() - up0 };
    };

    const warm: number[] = [];
    for (let i = 0; i < WARMUP_FRAMES; ++i) warm.push((await timeFrame(() => wiggle(i))).ms);

    const times: number[] = [];
    let uploadFrames = 0;
    let tilesUploaded = 0;
    const timed = view === 'pan' ? TIMED_PAN_FRAMES : TIMED_ORBIT_FRAMES;
    const height = engine.getCanvasCssSize().height;
    for (let i = 0; i < timed; ++i) {
      const f = await timeFrame(view === 'pan' ? () => engine.camera.pan(PAN_STEP_PX, 0, height) : () => wiggle(i));
      times.push(f.ms);
      if (f.uploads > 0) uploadFrames += 1;
      tilesUploaded += f.uploads;
    }
    const sum = summarizeFrameTimes(times);
    const st = engine.getStats();
    rows.push({
      points,
      view,
      renderedPoints: st.renderedPoints,
      visibleNodes: st.visibleNodes,
      residentNodes: st.residentNodes,
      vramUsedMB: Math.round(st.vramUsedBytes / 1024 / 1024),
      pointBudget: useSceneStore.getState().renderSettings.pointBudget,
      backend: st.backend,
      rasterizerMode: st.rasterizerMode,
      edl: useSceneStore.getState().renderSettings.edlEnabled,
      viewport: `${engine.getCanvasCssSize().width}x${engine.getCanvasCssSize().height}@${window.devicePixelRatio}`,
      frameMsMedian: sum.median,
      frameMsP90: sum.p90,
      frameMsMax: sum.max,
      timedFrames: times.length,
      warmupFramesOverBudget: summarizeFrameTimes(warm).overBudget,
      uploadFrames,
      tilesUploaded,
      settleMs: Math.round(settleMs),
    });
  }
  return rows;
}

export async function runGpuBench(sizes: number[]): Promise<GpuBenchRow[]> {
  const rows: GpuBenchRow[] = [];
  const store = useSceneStore.getState();
  hideAllEntities();
  for (const n of sizes) {
    const syn = await window.cnori.generateSyntheticCloud({ pointCount: n, includeRgb: true, includeIntensity: true });
    const oct = await window.cnori.buildOctree(syn.cloud.id);
    const eid = store.addPointCloudEntity({
      name: `bench ${n}`,
      cloudId: syn.cloud.id,
      octreeMeta: oct.meta,
      cloudSummary: syn.cloud,
      recordUndo: false,
    });
    await sleep(150); // React effect -> syncSceneLayers
    // H-29: the generated count (the engine clamps requests; a label must not claim more).
    rows.push(...(await benchEntityViews(eid, syn.cloud.pointCount)));
    // Release before the next size.
    useSceneStore.getState().removeEntities([eid]);
    useHistoryStore.getState().clear();
    await sleep(200);
  }
  return rows;
}
