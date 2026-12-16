/**
 * Phase 9.2: out-of-core stress run inside the real app (hidden smoke window):
 *   node scripts/run-electron.mjs --smoke-test --stress-file=<file> [--ram-budget-mb=N]
 * Opens the file through the normal open action (so a file over the RAM budget is streamed into a
 * mapped .cnori, H-27b3), then times the fit / close / pan views of it (gpuBench). Peak RAM is
 * measured from outside (the engine is another process); this reports what the app saw.
 */
import { openFilesAction } from '@ui/actions/workspaceActions';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { benchEntityViews, hideAllEntities, type GpuBenchRow } from '@ui/gpuBench';

export interface StressResult {
  file: string;
  ramBudgetMB: number;
  points: number;
  octreeNodes: number;
  openMs: number;
  /** The open job's log lines (ingest decision, buckets). */
  log: string[];
  views: GpuBenchRow[];
}

export async function runStressBench(file: string, ramBudgetMB: number): Promise<StressResult> {
  const MiB = 1024 * 1024;
  if (ramBudgetMB > 0) {
    // The same budget the viewport sets from the hardware tier; the open decision reads it.
    await window.cnori.setCacheBudget(ramBudgetMB * MiB);
  }
  hideAllEntities();
  const before = new Set(Object.keys(useSceneStore.getState().entities));
  const logsBefore = useSceneStore.getState().logs.length;

  const t0 = performance.now();
  await openFilesAction([file]);
  const openMs = performance.now() - t0;

  const st = useSceneStore.getState();
  const log = st.logs.slice(logsBefore).map((l) => `${l.level}: ${l.message}`);
  const added = Object.values(st.entities).filter((e) => !before.has(e.id) && e.kind === 'pointcloud');
  if (added.length === 0) {
    const failed = useJobStore.getState().jobs.find((j) => j.status === 'error');
    throw new Error(`stress: opening ${file} added no cloud (${failed?.error ?? log.join(' | ')})`);
  }
  const e = added[0];
  const meta = e.kind === 'pointcloud' ? e.octreeMeta : null;
  if (!meta) throw new Error('stress: the opened cloud has no octree');
  await new Promise((r) => setTimeout(r, 150)); // React effect -> syncSceneLayers
  const views = await benchEntityViews(e.id, meta.totalPoints);
  return {
    file,
    ramBudgetMB,
    points: meta.totalPoints,
    octreeNodes: meta.nodeCount,
    openMs: Math.round(openMs),
    log,
    views,
  };
}
