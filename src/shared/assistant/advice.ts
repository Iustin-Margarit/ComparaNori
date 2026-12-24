/**
 * Phase 8.2: checks a recipe's settings against what was measured on its clouds, and says why one
 * does not fit and what would. Plain rules, no model: every number in a message was measured.
 *
 * Only clear mismatches are reported (a radius that holds no neighbours, clouds that do not touch).
 * A recipe with no advice is not proven right; one with advice is nearly always wrong somewhere.
 */
import { paramApplies, pipeOp, type PipeStep, type StepParams } from '../pipeline/recipe';
import type { AlignmentFit } from '../pipeline/runner';
import { currentUnit, shortLength } from '../units';

/** What the checks need to know of one cloud, in the scene's unit and in the place where the scene shows it. */
export interface CloudFacts {
  pointCount: number;
  /** Shown bounds: min x, y, z, max x, y, z. */
  bounds: readonly [number, number, number, number, number, number];
  /** Median distance to the nearest neighbour. */
  spacing: number;
}

export interface Advice {
  text: string;
  /** Settings that solve it. */
  fix?: { label: string; params: StepParams };
}

/** Two digits that read well: 0.0437 → 0.045, 0.38 → 0.4. */
export function niceLength(v: number): number {
  if (!(v > 0) || !Number.isFinite(v)) return v;
  const p = 10 ** Math.floor(Math.log10(v));
  const m = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((n) => n * p >= v * 0.999) ?? 10;
  return Number((m * p).toPrecision(3));
}

const length = (v: number): string => shortLength(v, v >= 1 ? 3 : 2);

const diagonal = (f: CloudFacts): number => Math.hypot(f.bounds[3] - f.bounds[0], f.bounds[4] - f.bounds[1], f.bounds[5] - f.bounds[2]);

/** Distance between the two boxes; 0 when they touch. */
export function boxGap(a: CloudFacts, b: CloudFacts): number {
  const axis = (i: number): number => Math.max(0, a.bounds[i] - b.bounds[i + 3], b.bounds[i] - a.bounds[i + 3]);
  return Math.hypot(axis(0), axis(1), axis(2));
}

/** Share of the smaller box's ground area that both boxes cover. */
export function sharedArea(a: CloudFacts, b: CloudFacts): number {
  const side = (i: number): number => Math.max(0, Math.min(a.bounds[i + 3], b.bounds[i + 3]) - Math.max(a.bounds[i], b.bounds[i]));
  const area = (f: CloudFacts): number => (f.bounds[3] - f.bounds[0]) * (f.bounds[4] - f.bounds[1]);
  const smaller = Math.min(area(a), area(b));
  return smaller > 0 ? (side(0) * side(1)) / smaller : 1;
}

/** Other units a file is likely to come in. */
const UNITS: ReadonlyArray<[number, string]> = [
  [1000, 'millimetres'],
  [100, 'centimetres'],
  [3.2808, 'feet'],
];

function unitMismatch(a: CloudFacts, b: CloudFacts): string | null {
  const ratio = diagonal(b) / diagonal(a);
  if (!Number.isFinite(ratio) || ratio === 0) return null;
  for (const [factor, unit] of UNITS) {
    // Feet are close to a plain size difference, so the match must be tighter.
    const tolerance = factor < 10 ? 0.04 : 0.25;
    if (Math.abs(ratio / factor - 1) < tolerance) return `The reference is about ${factor < 10 ? '3.3' : factor} times larger. It may be in ${unit}.`;
    if (Math.abs((1 / ratio) / factor - 1) < tolerance) return `The reference is about ${factor < 10 ? '3.3' : factor} times smaller. This cloud may be in ${unit}.`;
  }
  return null;
}

function twoCloudAdvice(step: PipeStep, cloud: CloudFacts, ref: CloudFacts): Advice[] {
  const units = unitMismatch(cloud, ref);
  if (units) return [{ text: units }];
  const gap = boxGap(cloud, ref);
  const size = Math.min(diagonal(cloud), diagonal(ref));
  if (gap > 0) {
    const where = `The two clouds do not touch: they are ${length(gap)} apart.`;
    if (step.op === 'icp') return [{ text: `${where} ICP only works when they already lie close. Align them roughly first (Align in the toolbar).` }];
    return gap > size * 0.02 ? [{ text: `${where} Check that they use the same coordinates.` }] : [];
  }
  if (step.op !== 'icp') return [];
  const shared = sharedArea(cloud, ref);
  const overlap = step.params.overlap as number;
  const better = Math.max(10, Math.floor((shared * 100) / 5) * 5);
  // Seen from above the boxes always share at least as much as the clouds do.
  if (shared < 0.8 && overlap > better + 10) {
    return [
      {
        text: `The clouds share only about ${Math.round(shared * 100)}% of their area. With the overlap at ${overlap}%, the rest pulls the result away.`,
        fix: { label: `Set to ${better}%`, params: { overlap: better } },
      },
    ];
  }
  return [];
}

/** A setting that must be some multiple of the point spacing to work. */
interface LengthRule {
  param: string;
  /** In spacings: below `min` it does not work, above `max` it is slow and blurs. `use` is the advice. */
  min: number;
  use: number;
  max?: number;
  tooSmall: (value: string, spacing: string) => string;
}

const holdsFew = (value: string, spacing: string): string => `A radius of ${value} holds too few points: they are ${spacing} apart.`;

const LENGTH_RULES: Partial<Record<PipeStep['op'], readonly LengthRule[]>> = {
  noise: [{ param: 'radius', min: 2, use: 5, max: 100, tooSmall: holdsFew }],
  normals: [{ param: 'radius', min: 2, use: 12, max: 100, tooSmall: holdsFew }],
  features: [{ param: 'radius', min: 2.5, use: 12, max: 100, tooSmall: holdsFew }],
  ground: [{ param: 'clothResolution', min: 1.5, use: 5, tooSmall: (v, s) => `A cloth cell of ${v} is finer than the points (${s} apart), so it falls through.` }],
  volume: [{ param: 'gridStep', min: 1.2, use: 3, tooSmall: (v, s) => `Cells of ${v} are finer than the points (${s} apart), so many stay empty and are left out.` }],
  m3c2: [
    { param: 'normalScale', min: 5, use: 20, tooSmall: (v, s) => `A normal diameter of ${v} holds too few points: they are ${s} apart.` },
    { param: 'projScale', min: 4, use: 20, tooSmall: (v, s) => `A cylinder of ${v} holds too few points: they are ${s} apart.` },
  ],
};

/** Heights the cloud does not have: "above 5 m" on a site 300 m above sea level. */
function heightAdvice(step: PipeStep, cloud: CloudFacts): Advice[] {
  const [low, high] = [cloud.bounds[2], cloud.bounds[5]];
  const run = `The heights of this cloud run from ${low.toFixed(2)} to ${high.toFixed(2)} ${currentUnit()}`;
  if (step.op === 'scalarFilter' && /^(?:z|elevation \(z\))$/i.test((step.params.field as string).trim())) {
    const [min, max] = [step.params.min as number, step.params.max as number];
    if (max < low || min > high) return [{ text: `${run}, so nothing is left.` }];
    if (min <= low && max >= high) return [{ text: `${run}, so all points are kept.` }];
  }
  if (step.op === 'volume' && step.params.base === 'plane') {
    const z = step.params.planeZ as number;
    const reach = high - low;
    if (z < low - reach || z > high + reach) return [{ text: `${run}; a base at ${z} ${currentUnit()} is far outside them.` }];
  }
  return [];
}

/** M3C2 diameters that cover a large part of a small object. */
function sizeAdvice(step: PipeStep, cloud: CloudFacts, spacing: number): Advice[] {
  const size = diagonal(cloud);
  const large = ['normalScale', 'projScale'].filter((k) => (step.params[k] as number) > size / 10);
  if (step.op !== 'm3c2' || large.length === 0) return [];
  const value = niceLength(Math.max(size / 50, 20 * spacing));
  if (value >= (step.params[large[0]] as number)) return [];
  return [
    {
      text: `A diameter of ${length(step.params[large[0]] as number)} is large for a cloud ${length(size)} in size: it averages real changes away.`,
      fix: { label: `Set to ${length(value)}`, params: Object.fromEntries(large.map((k) => [k, value])) },
    },
  ];
}

function lengthAdvice(step: PipeStep, spacing: number): Advice[] {
  if (!(spacing > 0)) return [];
  const out: Advice[] = [];
  const texts: string[] = [];
  const params: StepParams = {};
  for (const rule of LENGTH_RULES[step.op] ?? []) {
    const def = pipeOp(step.op).params.find((p) => p.id === rule.param)!;
    if (def.type !== 'number' || !paramApplies(def, step.params)) continue;
    const value = step.params[rule.param] as number;
    const small = value < rule.min * spacing;
    if (!small && !(rule.max && value > rule.max * spacing)) continue;
    texts.push(
      small
        ? rule.tooSmall(length(value), length(spacing))
        : `A radius of ${length(value)} is large for points ${length(spacing)} apart: it is slow and smooths details away.`
    );
    params[rule.param] = Math.min(def.max, Math.max(def.min, niceLength(rule.use * spacing)));
  }
  if (texts.length > 0) {
    const values = [...new Set(Object.values(params) as number[])];
    out.push({ text: texts.join(' '), fix: { label: `Set to ${values.map(length).join(' and ')}`, params } });
  }
  if (step.op === 'subsample' && step.params.mode === 'spatial' && (step.params.minDistance as number) <= spacing) {
    const minDistance = niceLength(3 * spacing);
    out.push({
      text: `The points are already ${length(spacing)} apart, so this keeps nearly all of them.`,
      fix: { label: `Set to ${length(minDistance)}`, params: { minDistance } },
    });
  }
  if (step.op === 'noise' && step.params.method === 'duplicates' && (step.params.epsilon as number) >= spacing) {
    const epsilon = Number((spacing / 20).toPrecision(1));
    out.push({
      text: `Points are ${length(spacing)} apart, so a tolerance of ${length(step.params.epsilon as number)} removes real points too.`,
      fix: { label: `Set to ${length(epsilon)}`, params: { epsilon } },
    });
  }
  return out;
}

/** After an alignment, whatever its RMS error says. Limits measured on 13 pairs of real scans. */
export function alignmentAdvice(fit: AlignmentFit): Advice | null {
  if (fit.onSurface >= 0.35 && fit.near >= 0.3) return null;
  const found =
    fit.near < 0.3
      ? `only ${Math.round(fit.near * 100)}% of this cloud lies near the reference`
      : `only ${Math.round(fit.onSurface * 100)}% of the surfaces near each other are within ${length(fit.within)}`;
  return {
    text: `This alignment is probably wrong, even if the error looks small: ${found}. Look at it in the 3D view. Align the clouds roughly first (Align in the toolbar, with matching points or targets), then run ICP.`,
  };
}

/** Advice for every step that has some, by step id. A step is judged by the cloud as it reaches it. */
export function adviseRecipe(steps: readonly PipeStep[], cloud: CloudFacts | null, ref: CloudFacts | null): Record<string, Advice[]> {
  const out: Record<string, Advice[]> = {};
  if (!cloud) return out;
  let now = cloud;
  let aligned = false;
  for (const step of steps) {
    if (!step.enabled) continue;
    const coarser = ref && step.op === 'm3c2' ? Math.max(now.spacing, ref.spacing) : now.spacing;
    const advice = [
      ...lengthAdvice(step, coarser),
      ...sizeAdvice(step, now, coarser),
      ...(aligned ? [] : heightAdvice(step, now)),
      ...(ref && pipeOp(step.op).needs?.(step.params) === 'cloud' && step.op !== 'merge' && !(aligned && step.op !== 'icp') ? twoCloudAdvice(step, now, ref) : []),
    ];
    if (advice.length > 0) out[step.id] = advice;
    if (step.op === 'icp') aligned = true;
    if (step.op === 'subsample') {
      if (step.params.mode === 'spatial') now = { ...now, spacing: Math.max(now.spacing, step.params.minDistance as number) };
      else {
        const keep = Math.min(1, (step.params.targetCount as number) / now.pointCount);
        now = { ...now, pointCount: now.pointCount * keep, spacing: now.spacing / Math.sqrt(keep) };
      }
    }
  }
  return out;
}

/** The recipe with every fix applied, except to settings in `given` (those the user wrote). */
export function applyAdvice(
  steps: readonly PipeStep[],
  cloud: CloudFacts | null,
  ref: CloudFacts | null,
  given: Readonly<Record<string, readonly string[]>>
): PipeStep[] {
  let out = [...steps];
  // In order: a new subsampling distance changes what fits the steps after it.
  for (let i = 0; i < out.length; ++i) {
    const params: StepParams = {};
    for (const a of adviseRecipe(out, cloud, ref)[out[i].id] ?? []) {
      for (const [k, v] of Object.entries(a.fix?.params ?? {})) if (!given[out[i].id]?.includes(k)) params[k] = v;
    }
    if (Object.keys(params).length > 0) out = out.map((s, j) => (j === i ? { ...s, params: { ...s.params, ...params } } : s));
  }
  return out;
}
