/**
 * Phase 8.1: runs a recipe's steps on one cloud.
 *
 * Rules that keep a run safe to repeat:
 *  - The input cloud is never changed. Everything works on native clouds the run creates; operations
 *    that write into a cloud run on a copy-on-write clone.
 *  - The input is first put where the scene shows it, so every step works in shown coordinates
 *    (a gizmo move that was not baked yet counts, as in BL-086).
 *  - Each result has a key made of the input, the steps before it and their settings. A step whose
 *    key is in the cache is not run again, so changing one setting reruns only what depends on it.
 *    Steps that hand their cloud on unchanged (volume, export) do not enter the keys after them.
 *
 * It knows only the engine calls: no stores, no dialogs. The caller owns the job, the cache's
 * lifetime and what is shown afterwards.
 */
import { GEOM_FEATURE_FLAGS } from '@shared/ipc';
import type {
  C2CParams,
  CloudSummary,
  CnoriBridgeApi,
  CsfPreset,
  EmptyCellFillType,
  EntityTransformArg,
  IcpParams,
  NormalEstimationParams,
  OutlierFilterParams,
} from '@shared/ipc';
import { currentUnit, errorLength } from '../units';
import { effectiveParams, pipeOp, stepNeeds, type PipeStep, type StepParams } from './recipe';

export type PipeEngine = Pick<
  CnoriBridgeApi,
  | 'cloneCloud'
  | 'applyTransformToCloud'
  | 'subsampleCloud'
  | 'filterOutliers'
  | 'filterCloudByScalar'
  | 'estimateNormals'
  | 'computeGeometricFeatures'
  | 'evaluateSfExpression'
  | 'runCsf'
  | 'computeVolume2d5'
  | 'removeRaster'
  | 'mergeClouds'
  | 'runIcp'
  | 'computeC2CDistance'
  | 'computeC2MDistance'
  | 'computeM3C2Distance'
  | 'saveCloudFile'
  | 'computeCloudDna'
  | 'computeScalarHistogram'
>;

export interface PipeCloudInput {
  cloudId: number;
  version: number;
  name: string;
  /** Where the scene shows it (`shownTransform`). */
  shown: EntityTransformArg;
}

export interface PipeMeshInput {
  meshId: number;
  name: string;
  shown: EntityTransformArg;
}

/** A cloud of the run. Its points are in shown coordinates: it needs no entity transform. */
export interface PipeCloud {
  summary: CloudSummary;
  /** The scalar field computed last, for colouring; null when no step computed one. */
  field: string | null;
}

/** What one step gave. `cloud` is null for steps that hand their input on unchanged. */
export interface StepResult {
  cloud: PipeCloud | null;
  /** Clouds to show beside the result, with the ending of their name ("off-ground"). */
  extras: Array<PipeCloud & { suffix: string }>;
  /** One line for the step's card. */
  text: string;
  elapsedMs: number;
  /** Alignment steps: how well the surfaces match, measured apart from the alignment itself. */
  fit?: AlignmentFit;
}

/**
 * The RMS error of an alignment says nothing about whether it is right: it covers only the points that
 * match best, and dense floor around two scanners matches well in the wrong place too (two real scans
 * reported 4 mm while 7 m apart). So points spread evenly over the surfaces are checked instead.
 */
export interface AlignmentFit {
  /** Of the surface near the reference, the share that lies on it (within `within`), at the worst of three scales. 0..1 */
  onSurface: number;
  /** Share of the cloud's surface that is near the reference at all, at the finest scale. 0..1 */
  near: number;
  /** Metres. */
  within: number;
}

export interface StepCache {
  get(key: string): StepResult | undefined;
  set(key: string, result: StepResult): void;
  /** Drops old results to stay within the memory limit, but none with a cloud in `inUse`. */
  trim(inUse: ReadonlySet<number>): void;
}

export type StepStatus =
  | { state: 'running' }
  | { state: 'done'; result: StepResult; reused: boolean }
  | { state: 'failed'; error: string };

export interface PipeRunOptions {
  steps: readonly PipeStep[];
  input: PipeCloudInput;
  refCloud: PipeCloudInput | null;
  refMesh: PipeMeshInput | null;
  /** Engine bound to the run's job, reporting into [from, to] of the steps' share of its bar. */
  engine: (from: number, to: number) => PipeEngine;
  cache: StepCache;
  /** The file an export step writes. */
  exportPath: (step: PipeStep) => string;
  /** Throws when the run was cancelled. Native calls stop by themselves; this covers the gaps. */
  checkCancelled: () => void;
  onStep: (step: PipeStep, status: StepStatus, index: number, total: number) => void;
}

export interface PipeRunResult {
  final: PipeCloud;
  extras: StepResult['extras'];
  /** Files the export steps wrote, with the cloud as it was written. */
  exported: Array<{ path: string; summary: CloudSummary }>;
  ran: number;
  reused: number;
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

const placeKey = (id: number, version: number, shown: EntityTransformArg): string =>
  `${id}@${version}${shown ? `[${shown.join(',')}]` : ''}`;

export const inputKey = (input: PipeCloudInput): string => `in:${placeKey(input.cloudId, input.version, input.shown)}`;

/** The key of the result of `step` run on the result with key `prev`. */
export function stepKey(prev: string, step: PipeStep, refCloud: PipeCloudInput | null, refMesh: PipeMeshInput | null): string {
  const need = stepNeeds(step);
  const ref =
    need === 'cloud' && refCloud
      ? placeKey(refCloud.cloudId, refCloud.version, refCloud.shown)
      : need === 'mesh' && refMesh
        ? `m${placeKey(refMesh.meshId, 0, refMesh.shown)}`
        : '';
  return `${prev}|${step.op}${JSON.stringify(effectiveParams(step))}${ref}`;
}

/** Steps that give their input on as it is: the steps after them do not depend on them. */
export const isPassThrough = (step: Pick<PipeStep, 'op'>): boolean => step.op === 'volume' || step.op === 'export';

const count = (n: number): string => `${n.toLocaleString('en-US')} point${n === 1 ? '' : 's'}`;
const lengthText = (v: number): string =>
  currentUnit() === 'm' && v !== 0 && Math.abs(v) < 0.01 ? `${(v * 1000).toFixed(2)} mm` : `${v.toFixed(4)} ${currentUnit()}`;
const of = (kept: CloudSummary, before: CloudSummary): string =>
  `${kept.pointCount.toLocaleString('en-US')} of ${count(before.pointCount)}`;

const HEIGHT_NAMES = ['z', 'elevation (z)'];

/** The fields a filter step can use. The engine silently falls back to Z for any other name. */
export function filterFields(s: CloudSummary): string[] {
  return [
    ...new Set([
      'Z',
      ...(s.hasIntensity ? ['Intensity'] : []),
      ...(s.hasClassification ? ['Classification'] : []),
      ...s.scalarFieldNames,
    ]),
  ];
}

interface StepContext {
  engine: PipeEngine;
  input: PipeCloud;
  name: string;
  refCloud: PipeCloudInput | null;
  refMesh: PipeMeshInput | null;
  exportPath: (step: PipeStep) => string;
}

type StepRunner = (ctx: StepContext, p: StepParams, step: PipeStep) => Promise<StepResult>;

/** A recipe can come from a file, so a missing reference is reported, not assumed away. */
function reference(ctx: StepContext): PipeCloudInput {
  if (!ctx.refCloud) throw new Error('Choose a reference cloud');
  return ctx.refCloud;
}

/** The step's new cloud. The engine gives an empty one, or none, when a filter leaves no points. */
function replaced(summary: CloudSummary | undefined, field: string | null, text: string, elapsedMs: number): StepResult {
  if (!summary || summary.pointCount === 0) throw new Error('No points are left after this step');
  return { cloud: { summary, field }, extras: [], text, elapsedMs };
}

/** A copy the step may write into; the step's input stays as the steps before it left it. */
const copyOf = (ctx: StepContext): Promise<CloudSummary> => ctx.engine.cloneCloud(ctx.input.summary.id, ctx.name);

type FitEngine = Pick<PipeEngine, 'computeCloudDna' | 'subsampleCloud' | 'computeC2CDistance' | 'computeScalarHistogram'>;

/**
 * Checks an alignment apart from its RMS error; null when it could not be measured. `movedId` must hold
 * the aligned points themselves, with no transform left to apply. Its temporary clouds belong to the
 * engine's job.
 */
export async function alignmentFit(engine: FitEngine, ref: Pick<PipeCloudInput, 'cloudId' | 'shown'>, movedId: number): Promise<AlignmentFit | null> {
  try {
    const [r, m] = [await engine.computeCloudDna(ref.cloudId), await engine.computeCloudDna(movedId)];
    const scale = ref.shown ? Math.hypot(ref.shown[0], ref.shown[4], ref.shown[8]) : 1;
    const step = Math.max(Math.min(r.bboxDiagonal * scale, m.bboxDiagonal) / 400, 4 * Math.max(r.spacingP50 * scale, m.spacingP50));
    if (!r.ok || !m.ok || !(step > 0)) return null;
    const at = async (d: number): Promise<AlignmentFit> => {
      const even = (await engine.subsampleCloud(movedId, { mode: 'spatial', minDistance: d })).cloud;
      const res = await engine.computeC2CDistance(ref.cloudId, even.id, { localModel: 'none', maxDistance: 16 * d }, ref.shown, null);
      const h = await engine.computeScalarHistogram(res.cloud.id, res.primaryScalarField, 1024);
      const upTo = (r: number): number => h.bins.reduce((n, c, i) => n + (h.min + ((i + 0.5) * (h.max - h.min)) / h.bins.length <= r ? c : 0), 0);
      const near = upTo(4 * d);
      return { onSurface: near > 0 ? upTo(d / 2) / near : 0, near: near / even.pointCount, within: d / 2 };
    };
    // Surfaces that miss by a few steps count as "not near" at the finest scale only.
    const fits = [await at(step), await at(2 * step), await at(4 * step)];
    const worst = fits.reduce((a, b) => (b.onSurface < a.onSurface ? b : a));
    return { ...worst, near: fits[0].near };
  } catch {
    return null; // the alignment itself worked; a stopped job ends at the next check
  }
}

const RUNNERS: Record<PipeStep['op'], StepRunner> = {
  subsample: async (ctx, p) => {
    const { summary, field } = ctx.input;
    const res = await ctx.engine.subsampleCloud(
      summary.id,
      p.mode === 'random'
        ? { mode: 'random', targetCount: p.targetCount as number }
        : { mode: 'spatial', minDistance: p.minDistance as number }
    );
    return replaced(res.cloud, field, `Kept ${of(res.cloud, summary)}`, res.elapsedMs);
  },

  noise: async (ctx, p) => {
    const { summary, field } = ctx.input;
    const method = p.method as OutlierFilterParams['method'];
    const res = await ctx.engine.filterOutliers(summary.id, {
      ...(p as Partial<OutlierFilterParams>),
      method,
      ...(method === 'noise' ? { useKnn: false, useQuadric: false, relativeError: false, removeIsolated: true } : {}),
      splitOutliers: false,
    });
    return replaced(res.clouds.at(0), field, `Removed ${count(res.removedCount)}`, res.elapsedMs);
  },

  scalarFilter: async (ctx, p) => {
    const { summary, field } = ctx.input;
    const name = (p.field as string).trim();
    const isHeight = HEIGHT_NAMES.includes(name.toLowerCase()) && !summary.scalarFieldNames.includes(name);
    const fields = filterFields(summary);
    const used = isHeight ? 'Z' : fields.find((f) => f === name) ?? fields.find((f) => f.toLowerCase() === name.toLowerCase());
    if (!used) throw new Error(`This cloud has no field "${name}". It has ${fields.join(', ')}`);
    // The engine compares stored heights; the recipe holds real ones, valid for any cloud.
    const shift = isHeight ? summary.globalShift[2] : 0;
    const res = await ctx.engine.filterCloudByScalar(summary.id, used, (p.min as number) - shift, (p.max as number) - shift, false);
    const kept = res.clouds.at(0);
    return replaced(kept, field, kept ? `Kept ${of(kept, summary)}` : '', res.elapsedMs);
  },

  normals: async (ctx, p) => {
    const copy = await copyOf(ctx);
    const res = await ctx.engine.estimateNormals(copy.id, {
      model: p.model as NormalEstimationParams['model'],
      orient: p.orient as NormalEstimationParams['orient'],
      radius: p.radius as number,
      useKnn: false,
    });
    return replaced(res.cloud, ctx.input.field, `Normals for ${count(res.cloud.pointCount)}`, res.elapsedMs);
  },

  features: async (ctx, p) => {
    const copy = await copyOf(ctx);
    const mask = (p.features as string[]).reduce((m, f) => m | GEOM_FEATURE_FLAGS[f as keyof typeof GEOM_FEATURE_FLAGS], 0);
    const res = await ctx.engine.computeGeometricFeatures(copy.id, p.radius as number, mask);
    return replaced(res.cloud, res.createdFields[0] ?? ctx.input.field, `Added ${res.createdFields.join(', ')}`, res.elapsedMs);
  },

  calculator: async (ctx, p) => {
    const copy = await copyOf(ctx);
    const res = await ctx.engine.evaluateSfExpression(copy.id, p.expression as string, (p.output as string).trim());
    return replaced(res.cloud, res.fieldName, `${res.fieldName} from ${Number(res.min.toPrecision(7))} to ${Number(res.max.toPrecision(7))}`, res.elapsedMs);
  },

  ground: async (ctx, p) => {
    const res = await ctx.engine.runCsf(ctx.input.summary.id, {
      preset: p.preset as CsfPreset,
      clothResolution: p.clothResolution as number,
      classThreshold: p.classThreshold as number,
      generateClothMesh: false,
    });
    const keepGround = p.keep === 'ground';
    const [kept, other] = keepGround ? [res.groundCloud, res.offGroundCloud] : [res.offGroundCloud, res.groundCloud];
    const { field } = ctx.input;
    return {
      ...replaced(kept, field, `Ground ${count(res.groundCount)}, everything else ${count(res.offGroundCount)}`, res.elapsedMs),
      extras: p.addOther && other.pointCount > 0 ? [{ summary: other, field, suffix: keepGround ? 'off-ground' : 'ground' }] : [],
    };
  },

  volume: async (ctx, p) => {
    const plane = p.base === 'plane';
    const ref = plane ? null : reference(ctx);
    const res = await ctx.engine.computeVolume2d5(
      ref?.cloudId ?? null,
      ctx.input.summary.id,
      {
        gridStep: p.gridStep as number,
        emptyFill: p.emptyFill as EmptyCellFillType,
        useConstantPlane: plane,
        constantPlaneZ: plane ? (p.planeZ as number) : 0,
        generateDiffCloud: p.addDifference as boolean,
        generateDiffMesh: false,
        unit: currentUnit(),
      },
      ref?.shown ?? null,
      null
    );
    void ctx.engine.removeRaster(res.rasterId); // H-07: the difference grid is not used after this
    const u = currentUnit();
    return {
      cloud: null,
      extras: res.diffCloud
        ? [{ summary: res.diffCloud, field: res.diffCloud.scalarFieldNames[0] ?? null, suffix: 'height difference' }]
        : [],
      text: `Fill ${res.fillVolume.toFixed(2)} ${u}³, cut ${res.cutVolume.toFixed(2)} ${u}³, net ${res.netVolume.toFixed(2)} ${u}³ over ${res.matchedArea.toFixed(1)} ${u}²`,
      elapsedMs: res.elapsedMs,
    };
  },

  merge: async (ctx) => {
    const ref = reference(ctx);
    const t0 = performance.now();
    const merged = await ctx.engine.mergeClouds([ctx.input.summary.id, ref.cloudId], ctx.name, [null, ref.shown]);
    return replaced(merged, ctx.input.field, `${count(merged.pointCount)} together with ${ref.name}`, performance.now() - t0);
  },

  icp: async (ctx, p) => {
    const ref = reference(ctx);
    const copy = await copyOf(ctx);
    const res = await ctx.engine.runIcp(
      ref.cloudId,
      copy.id,
      {
        mode: p.mode as IcpParams['mode'],
        maxIterations: p.maxIterations as number,
        sampleLimit: p.sampleLimit as number,
        overlapRatio: (p.overlap as number) / 100,
        robustKernel: p.robustKernel as IcpParams['robustKernel'],
      },
      true,
      ref.shown,
      null
    );
    const best = (p.overlap as number) < 100 ? ` over the best ${p.overlap}%` : '';
    const text = `RMS error ${errorLength(res.finalRms)}${best} after ${res.iterations} iterations`;
    const fit = await alignmentFit(ctx.engine, ref, (res.cloud ?? copy).id);
    return { ...replaced(res.cloud ?? copy, ctx.input.field, text, res.elapsedMs), ...(fit ? { fit } : {}) };
  },

  c2c: async (ctx, p) => {
    const ref = reference(ctx);
    const copy = await copyOf(ctx);
    const res = await ctx.engine.computeC2CDistance(ref.cloudId, copy.id, p as C2CParams, ref.shown, null);
    // Areas that only one cloud covers pull the average up; the middle value stays honest.
    const h = await ctx.engine.computeScalarHistogram(res.cloud.id, res.primaryScalarField, 65_536);
    let [i, n] = [0, 0];
    while (i < h.bins.length && (n += h.bins[i]) * 2 < h.totalCount) ++i;
    const half = h.min + ((i + 1) * (h.max - h.min)) / h.bins.length;
    return replaced(res.cloud, res.primaryScalarField, `Half within ${lengthText(half)}, average ${lengthText(res.mean)}, largest ${lengthText(res.maxVal)}`, res.elapsedMs);
  },

  c2m: async (ctx, p) => {
    if (!ctx.refMesh) throw new Error('Choose a reference mesh');
    const copy = await copyOf(ctx);
    const res = await ctx.engine.computeC2MDistance(ctx.refMesh.meshId, copy.id, p, ctx.refMesh.shown, null);
    return replaced(res.cloud, res.primaryScalarField, `From ${lengthText(res.minVal)} to ${lengthText(res.maxVal)}`, res.elapsedMs);
  },

  m3c2: async (ctx, p) => {
    const ref = reference(ctx);
    const copy = await copyOf(ctx);
    const res = await ctx.engine.computeM3C2Distance(copy.id, ref.cloudId, p, null, ref.shown);
    return replaced(res.cloud, res.primaryScalarField, `Average ${lengthText(res.mean)} over ${count(res.validCount)}`, res.elapsedMs);
  },

  export: async (ctx, _p, step) => {
    const path = ctx.exportPath(step);
    // Written from a copy that has the input's name: some formats store the name.
    const copy = await copyOf(ctx);
    const res = await ctx.engine.saveCloudFile(copy.id, path, true);
    return { cloud: null, extras: [], text: `Saved ${path.split(/[\\/]/).pop()}`, elapsedMs: res.elapsedMs };
  },
};

/** The input as the scene shows it: itself, or a moved copy when it has a transform not yet baked. */
async function placedInput(opts: PipeRunOptions, key: string): Promise<PipeCloud> {
  const cached = opts.cache.get(key)?.cloud;
  if (cached) return cached;
  const engine = opts.engine(0, 0);
  let summary = await engine.cloneCloud(opts.input.cloudId, opts.input.name);
  if (opts.input.shown) summary = await engine.applyTransformToCloud(summary.id, IDENTITY, true, opts.input.shown);
  const cloud: PipeCloud = { summary, field: null };
  opts.cache.set(key, { cloud, extras: [], text: '', elapsedMs: 0 });
  return cloud;
}

/** Runs every enabled step. Throws at the first that fails; what ran before it stays in the cache. */
export async function runPipeline(opts: PipeRunOptions): Promise<PipeRunResult> {
  const steps = opts.steps.filter((s) => s.enabled);
  let key = inputKey(opts.input);
  opts.checkCancelled();
  let current = await placedInput(opts, key);
  const out: PipeRunResult = { final: current, extras: [], exported: [], ran: 0, reused: 0 };

  for (const [i, step] of steps.entries()) {
    opts.checkCancelled();
    const resultKey = stepKey(key, step, opts.refCloud, opts.refMesh);
    // A file is written every time: the user may have moved or changed it since.
    let result = step.op === 'export' ? undefined : opts.cache.get(resultKey);
    const reused = result !== undefined;
    if (!result) {
      opts.onStep(step, { state: 'running' }, i, steps.length);
      try {
        const engine = opts.engine(i / steps.length, (i + 1) / steps.length);
        const params = effectiveParams(step);
        result = await RUNNERS[step.op]({ ...opts, engine, input: current, name: opts.input.name }, params, step);
        opts.checkCancelled();
      } catch (err) {
        const error = err instanceof Error ? err.message : String(err);
        opts.onStep(step, { state: 'failed', error }, i, steps.length);
        throw err;
      }
      if (step.op === 'export') out.exported.push({ path: opts.exportPath(step), summary: current.summary });
      else opts.cache.set(resultKey, result);
    }
    if (reused) out.reused++;
    else out.ran++;
    out.extras.push(...result.extras);
    if (result.cloud) current = result.cloud;
    if (!isPassThrough(step)) key = resultKey;
    opts.cache.trim(new Set([current, ...out.extras].map((c) => c.summary.id)));
    opts.onStep(step, { state: 'done', result, reused }, i, steps.length);
  }
  out.final = current;
  return out;
}

/** "Step 2 (Remove noise)", for messages about a step. */
export const stepTitle = (steps: readonly PipeStep[], step: PipeStep): string =>
  `Step ${steps.findIndex((s) => s.id === step.id) + 1} (${pipeOp(step.op).label})`;
