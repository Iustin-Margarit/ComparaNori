/**
 * Phase 8.1: processing recipes (`.cnori-pipe`).
 *
 * A recipe is an ordered list of steps with their settings. Each step takes the cloud the previous
 * step gave and hands on a new one; a step that needs a second input uses the reference cloud or the
 * reference mesh. Which clouds a recipe runs on is chosen in the app and is never in the file, so a
 * recipe can be shared and used on other data.
 *
 * `PIPE_OPS` is the single description of every operation: the panel draws its controls from it and
 * `parseRecipe` checks files against it. A file that does not match is refused with a message that
 * names the step and the setting; nothing is guessed, because a guessed setting is a wrong result.
 *
 * Free of UI, Node and engine imports, so batch runs (8.5) and the assistant (8.2) can use it.
 */

export const PIPE_EXT = 'cnori-pipe';
export const PIPE_FORMAT = 'cnori-pipe';
export const PIPE_VERSION = 1;
export const MAX_PIPE_BYTES = 1024 * 1024;
export const MAX_PIPE_STEPS = 64;
const MAX_NAME_LENGTH = 120;
const MAX_DESCRIPTION_LENGTH = 2000;

export type PipeOpId =
  | 'subsample'
  | 'noise'
  | 'normals'
  | 'features'
  | 'scalarFilter'
  | 'calculator'
  | 'ground'
  | 'merge'
  | 'icp'
  | 'c2c'
  | 'c2m'
  | 'm3c2'
  | 'volume'
  | 'export';

export type PipeOpGroup = 'clean' | 'compute' | 'terrain' | 'compare' | 'output';

/** What a step uses besides the cloud it is given. */
export type PipeInput = 'cloud' | 'mesh';

export type ParamValue = number | boolean | string | string[];
export type StepParams = Record<string, ParamValue>;

/** The setting is shown, sent and checked only while another one has one of these values. */
interface ParamCondition {
  param: string;
  in: readonly ParamValue[];
}

interface ParamBase {
  id: string;
  label: string;
  /** Longer explanation, shown as a tooltip. */
  title?: string;
  when?: ParamCondition;
}

export interface NumberParam extends ParamBase {
  type: 'number';
  default: number;
  min: number;
  max: number;
  step: number;
  integer?: boolean;
  unit?: string;
}

export interface SelectParam extends ParamBase {
  type: 'select';
  default: string;
  options: ReadonlyArray<{ value: string; label: string }>;
}

export interface BoolParam extends ParamBase {
  type: 'bool';
  default: boolean;
}

export interface TextParam extends ParamBase {
  type: 'text';
  default: string;
  maxLength: number;
  placeholder?: string;
  /** 'field': the name of a scalar field of the cloud, so the panel can suggest some. */
  suggest?: 'field';
}

/** Several of a fixed set of names; at least one is needed to run. */
export interface FlagsParam extends ParamBase {
  type: 'flags';
  default: readonly string[];
  options: ReadonlyArray<{ value: string; label: string }>;
}

export type ParamDef = NumberParam | SelectParam | BoolParam | TextParam | FlagsParam;

export interface PipeOpDef {
  id: PipeOpId;
  label: string;
  /** One plain sentence on what the step does. */
  hint: string;
  /** Shown under the step's settings, for what their labels cannot say. */
  note?: string;
  group: PipeOpGroup;
  params: readonly ParamDef[];
  /** The second input this step needs with these settings. */
  needs?: (params: StepParams) => PipeInput | null;
}

const num = (
  id: string,
  label: string,
  value: number,
  min: number,
  max: number,
  step: number,
  extra: Partial<Pick<NumberParam, 'integer' | 'unit' | 'title' | 'when'>> = {}
): NumberParam => ({ type: 'number', id, label, default: value, min, max, step, ...extra });

const FEATURES: ReadonlyArray<{ value: string; label: string }> = [
  { value: 'ROUGHNESS', label: 'Roughness' },
  { value: 'PLANARITY', label: 'Planarity' },
  { value: 'LINEARITY', label: 'Linearity' },
  { value: 'SPHERICITY', label: 'Sphericity' },
  { value: 'VERTICALITY', label: 'Verticality' },
  { value: 'SURFACE_DENSITY', label: 'Surface density' },
  { value: 'VOLUME_DENSITY', label: 'Volume density' },
  { value: 'NEIGHBOR_COUNT', label: 'Neighbor count' },
  { value: 'MEAN_CURVATURE', label: 'Mean curvature' },
  { value: 'GAUSSIAN_CURVATURE', label: 'Gaussian curvature' },
  { value: 'SURFACE_VARIATION', label: 'Surface variation' },
  { value: 'ANISOTROPY', label: 'Anisotropy' },
  { value: 'OMNIVARIANCE', label: 'Omnivariance' },
  { value: 'EIGENENTROPY', label: 'Eigenentropy' },
  { value: 'EIGEN_SUM', label: 'Eigenvalue sum' },
  { value: 'PCA1', label: 'PCA1' },
  { value: 'PCA2', label: 'PCA2' },
];

/** Every operation a recipe can hold, in the order the "Add step" menu lists them. */
export const PIPE_OPS: readonly PipeOpDef[] = [
  {
    id: 'subsample',
    label: 'Subsample',
    hint: 'Keep fewer points',
    group: 'clean',
    params: [
      {
        type: 'select',
        id: 'mode',
        label: 'Method',
        default: 'spatial',
        options: [
          { value: 'spatial', label: 'Even spacing' },
          { value: 'random', label: 'Random, fixed count' },
        ],
      },
      num('minDistance', 'Min spacing', 0.05, 0.0001, 1000, 0.01, {
        title: 'Points closer together than this are thinned out. Below the point spacing it changes almost nothing.',
        unit: 'm', when: { param: 'mode', in: ['spatial'] },
      }),
      num('targetCount', 'Points to keep', 100_000, 10, 4_000_000_000, 10_000, { integer: true, when: { param: 'mode', in: ['random'] } }),
    ],
  },
  {
    id: 'noise',
    label: 'Remove noise',
    hint: 'Drop stray and duplicate points',
    group: 'clean',
    params: [
      {
        type: 'select',
        id: 'method',
        label: 'Method',
        default: 'sor',
        options: [
          { value: 'sor', label: 'Statistical (SOR)' },
          { value: 'ror', label: 'Few neighbors in radius (ROR)' },
          { value: 'noise', label: 'Far from local surface' },
          { value: 'duplicates', label: 'Duplicate points' },
        ],
      },
      num('k', 'Neighbors', 6, 1, 128, 1, {
        title: 'How many nearest points each point is compared with. More makes the filter calmer and slower.',
        integer: true, when: { param: 'method', in: ['sor'] },
      }),
      num('nSigma', 'Std. deviations', 1, 0.01, 100, 0.1, {
        title: 'Points farther from their neighbors than the mean distance plus this many standard deviations are removed.',
        when: { param: 'method', in: ['sor'] },
      }),
      num('radius', 'Radius', 0.25, 0.0001, 1000, 0.05, {
        title: 'How far around each point to look. It should hold several points: at least three times the point spacing.',
        unit: 'm', when: { param: 'method', in: ['ror', 'noise'] },
      }),
      num('minNeighbors', 'Min neighbors', 4, 1, 100_000, 1, {
        title: 'Points with fewer neighbors than this inside the radius are removed.',
        integer: true, when: { param: 'method', in: ['ror'] },
      }),
      num('maxError', 'Max error', 0.01, 0.000001, 1000, 0.005, {
        unit: 'm',
        title: 'Points farther than this from the surface fitted to their neighbors are removed.',
        when: { param: 'method', in: ['noise'] },
      }),
      num('epsilon', 'Tolerance', 0.001, 0, 1000, 0.001, {
        title: 'Points closer together than this count as the same point. Keep it well below the point spacing.',
        unit: 'm', when: { param: 'method', in: ['duplicates'] },
      }),
    ],
  },
  {
    id: 'scalarFilter',
    label: 'Filter by scalar field',
    hint: 'Keep points whose value is in a range',
    group: 'clean',
    params: [
      { type: 'text', id: 'field', label: 'Field', default: 'Z', maxLength: 128, placeholder: 'Z', suggest: 'field' },
      num('min', 'From', 0, -1e12, 1e12, 0.1),
      num('max', 'To', 100, -1e12, 1e12, 0.1),
    ],
  },
  {
    id: 'normals',
    label: 'Compute normals',
    hint: 'Surface direction at every point',
    group: 'compute',
    params: [
      {
        type: 'select',
        id: 'model',
        label: 'Surface model',
        default: 'plane',
        options: [
          { value: 'plane', label: 'Plane' },
          { value: 'quadric', label: 'Quadric' },
          { value: 'triangulation', label: 'Triangulation' },
        ],
      },
      num('radius', 'Radius', 0.35, 0.0001, 1000, 0.05, {
        title: 'The surface at a point is fitted to its neighbors within this distance. Larger smooths edges, smaller follows noise.',
        unit: 'm',
      }),
      {
        type: 'select',
        id: 'orient',
        label: 'Point them',
        default: 'mst',
        options: [
          { value: 'mst', label: 'Consistently (MST)' },
          { value: 'sensor', label: 'To the scanner' },
          { value: '+z', label: 'Up (+Z)' },
          { value: '-z', label: 'Down (−Z)' },
          { value: 'none', label: 'As computed' },
        ],
      },
    ],
  },
  {
    id: 'features',
    label: 'Geometric features',
    hint: 'Roughness, planarity and others as scalar fields',
    group: 'compute',
    params: [
      num('radius', 'Radius', 0.5, 0.0001, 1000, 0.05, {
        title: 'The size of the details to describe: each value comes from the neighbors within this distance.',
        unit: 'm',
      }),
      { type: 'flags', id: 'features', label: 'Features', default: ['ROUGHNESS'], options: FEATURES },
    ],
  },
  {
    id: 'calculator',
    label: 'Scalar field calculator',
    hint: 'New field from an expression',
    note:
      'GX, GY, GZ are the real coordinates. X, Y, Z are the stored ones, counted from an origin that can differ from cloud to cloud. ' +
      'You can also use R, G, B, Nx, Ny, Nz, Intensity and any field by its name.',
    group: 'compute',
    params: [
      { type: 'text', id: 'expression', label: 'Expression', default: 'GZ', maxLength: 512, placeholder: 'GZ - 100' },
      { type: 'text', id: 'output', label: 'New field', default: 'Result', maxLength: 64, placeholder: 'Result' },
    ],
  },
  {
    id: 'ground',
    label: 'Find ground',
    hint: 'Separate the ground from everything on it (CSF)',
    group: 'terrain',
    params: [
      {
        type: 'select',
        id: 'preset',
        label: 'Terrain',
        default: 'relief',
        options: [
          { value: 'steepSlope', label: 'Steep slopes' },
          { value: 'relief', label: 'Hills' },
          { value: 'flat', label: 'Flat' },
        ],
      },
      num('clothResolution', 'Cloth cell', 1, 0.01, 1000, 0.1, {
        title: 'The ground is found by draping a cloth over the upside-down cloud. A smaller cell follows small ground shapes, a larger one ignores bushes and cars.',
        unit: 'm',
      }),
      num('classThreshold', 'Distance to cloth', 0.5, 0.001, 1000, 0.05, {
        title: 'Points closer than this to the cloth count as ground.',
        unit: 'm',
      }),
      {
        type: 'select',
        id: 'keep',
        label: 'Continue with',
        default: 'ground',
        options: [
          { value: 'ground', label: 'Ground' },
          { value: 'offGround', label: 'Everything else' },
        ],
      },
      { type: 'bool', id: 'addOther', label: 'Also add the other part', default: false },
    ],
  },
  {
    id: 'volume',
    label: 'Cut / fill volume',
    hint: 'Volume between this cloud and a base surface',
    group: 'terrain',
    needs: (p) => (p.base === 'plane' ? null : 'cloud'),
    params: [
      {
        type: 'select',
        id: 'base',
        label: 'Base surface',
        default: 'cloud',
        options: [
          { value: 'cloud', label: 'Reference cloud' },
          { value: 'plane', label: 'Flat, at a height' },
        ],
      },
      num('planeZ', 'Base height Z', 0, -1e7, 1e7, 0.5, { unit: 'm', when: { param: 'base', in: ['plane'] } }),
      num('gridStep', 'Grid cell', 0.5, 0.001, 10_000, 0.1, {
        title: 'Heights are averaged in square cells of this size. Cells smaller than the point spacing stay empty.',
        unit: 'm',
      }),
      {
        type: 'select',
        id: 'emptyFill',
        label: 'Empty cells',
        default: 'leaveEmpty',
        options: [
          { value: 'leaveEmpty', label: 'Leave out' },
          { value: 'linear', label: 'Interpolate' },
        ],
      },
      { type: 'bool', id: 'addDifference', label: 'Add the height difference cloud', default: false },
    ],
  },
  {
    id: 'merge',
    label: 'Merge with reference',
    hint: 'Join the reference cloud to this one',
    group: 'compare',
    needs: () => 'cloud',
    params: [],
  },
  {
    id: 'icp',
    label: 'Align to reference (ICP)',
    hint: 'Fine registration; the clouds must already lie close',
    group: 'compare',
    needs: () => 'cloud',
    params: [
      {
        type: 'select',
        id: 'mode',
        label: 'Method',
        default: 'pointToPlane',
        options: [
          { value: 'pointToPlane', label: 'Point to plane' },
          { value: 'pointToPoint', label: 'Point to point' },
        ],
      },
      num('overlap', 'Overlap', 100, 10, 100, 5, {
        title: 'How much of this cloud is also in the reference. The rest is ignored, so that it does not pull the alignment away.',
        unit: '%',
      }),
      num('maxIterations', 'Max iterations', 40, 1, 1000, 5, { integer: true }),
      num('sampleLimit', 'Sample points', 50_000, 100, 10_000_000, 10_000, {
        title: 'How many points the alignment is computed from. All points are moved.',
        integer: true,
      }),
      {
        type: 'select',
        id: 'robustKernel',
        label: 'Outliers',
        default: 'huber',
        options: [
          { value: 'none', label: 'Count fully' },
          { value: 'huber', label: 'Reduce (Huber)' },
          { value: 'tukey', label: 'Ignore far ones (Tukey)' },
        ],
      },
    ],
  },
  {
    id: 'c2c',
    label: 'Distance to cloud (C2C)',
    hint: 'Distance of every point to the reference cloud',
    group: 'compare',
    needs: () => 'cloud',
    params: [
      {
        type: 'select',
        id: 'localModel',
        label: 'Local surface',
        default: 'none',
        options: [
          { value: 'none', label: 'Nearest point' },
          { value: 'plane', label: 'Plane' },
          { value: 'tri2d5', label: 'Triangulation' },
          { value: 'quadric', label: 'Quadric' },
        ],
      },
      num('kNeighbors', 'Neighbors', 12, 3, 128, 1, {
        title: 'How many reference points the local surface is fitted to.',
        integer: true, when: { param: 'localModel', in: ['plane', 'tri2d5', 'quadric'] },
      }),
      { type: 'bool', id: 'splitXyz', label: 'Also store X, Y, Z parts', default: false },
    ],
  },
  {
    id: 'c2m',
    label: 'Distance to mesh (C2M)',
    hint: 'Distance of every point to the reference mesh',
    group: 'compare',
    needs: () => 'mesh',
    params: [
      { type: 'bool', id: 'signedDistance', label: 'Signed (inside is negative)', default: true },
      { type: 'bool', id: 'flipNormals', label: 'Swap inside and outside', default: false },
    ],
  },
  {
    id: 'm3c2',
    label: 'Change along normals (M3C2)',
    hint: 'Signed change from this cloud to the reference cloud',
    group: 'compare',
    needs: () => 'cloud',
    params: [
      num('normalScale', 'Normal diameter', 0.5, 0.0001, 1000, 0.1, {
        title: 'The surface direction is taken from the points inside this diameter. It should be about 20 times the roughness of the surface.',
        unit: 'm',
      }),
      num('projScale', 'Cylinder diameter', 0.5, 0.0001, 1000, 0.1, {
        title: 'The points of both clouds inside a cylinder this wide are averaged before they are compared. It should hold at least 20 points.',
        unit: 'm',
      }),
      num('maxDepth', 'Max distance', 2, 0.0001, 10_000, 0.5, {
        title: 'How far along the surface direction to look for the other cloud. Larger than the biggest change you expect.',
        unit: 'm',
      }),
      num('registrationError', 'Registration error', 0.01, 0, 1000, 0.005, {
        title: 'How well the two clouds are aligned. Changes smaller than this are not counted as significant.',
        unit: 'm',
      }),
    ],
  },
  {
    id: 'export',
    label: 'Save to file',
    hint: 'Write the cloud as it is at this step',
    group: 'output',
    params: [
      {
        type: 'select',
        id: 'format',
        label: 'Format',
        default: 'laz',
        options: [
          { value: 'laz', label: 'LAZ' },
          { value: 'las', label: 'LAS' },
          { value: 'e57', label: 'E57' },
          { value: 'ply', label: 'PLY' },
          { value: 'xyz', label: 'XYZ text' },
          { value: 'pcd', label: 'PCD' },
        ],
      },
    ],
  },
];

export interface PipeStep {
  /** Identifies the step while the app runs (cards, undo); not in the file. */
  id: string;
  op: PipeOpId;
  enabled: boolean;
  params: StepParams;
}

export interface Recipe {
  name: string;
  description: string;
  steps: PipeStep[];
}

/** A recipe file that cannot be used; the message is written for the user. */
export class RecipeError extends Error {}

const OPS_BY_ID = new Map<string, PipeOpDef>(PIPE_OPS.map((o) => [o.id, o]));

export function pipeOp(id: PipeOpId): PipeOpDef {
  const def = OPS_BY_ID.get(id);
  if (!def) throw new Error(`unknown pipeline operation '${id}'`);
  return def;
}

let nextStepSeq = 1;
const newStepId = (): string => `step-${nextStepSeq++}`;

const copyValue = (v: ParamValue | readonly string[]): ParamValue => (Array.isArray(v) ? [...v] : (v as ParamValue));

export function defaultParams(op: PipeOpId): StepParams {
  return Object.fromEntries(pipeOp(op).params.map((p) => [p.id, copyValue(p.default)]));
}

export function makeStep(op: PipeOpId, params: StepParams = {}, enabled = true): PipeStep {
  return { id: newStepId(), op, enabled, params: { ...defaultParams(op), ...params } };
}

export const emptyRecipe = (): Recipe => ({ name: 'New recipe', description: '', steps: [] });

/** Whether a setting applies with the step's other settings. */
export function paramApplies(def: ParamDef, params: StepParams): boolean {
  return !def.when || def.when.in.includes(params[def.when.param]);
}

/** The settings that have an effect: two steps with equal ones give equal results. */
export function effectiveParams(step: Pick<PipeStep, 'op' | 'params'>): StepParams {
  return Object.fromEntries(
    pipeOp(step.op)
      .params.filter((p) => paramApplies(p, step.params))
      .map((p) => [p.id, step.params[p.id]])
  );
}

export function stepNeeds(step: Pick<PipeStep, 'op' | 'params'>): PipeInput | null {
  return pipeOp(step.op).needs?.(step.params) ?? null;
}

const shown = (v: unknown): string => {
  const s = typeof v === 'string' ? `"${v}"` : (JSON.stringify(v) ?? String(v));
  return s.length > 40 ? `${s.slice(0, 40)}…` : s;
};

/** Why `v` is not a value of `def`, or null when it is. */
export function paramProblem(def: ParamDef, v: unknown): string | null {
  const bad = (rule: string): string => `"${def.label}" must be ${rule}, not ${shown(v)}`;
  switch (def.type) {
    case 'number':
      if (typeof v !== 'number' || !Number.isFinite(v)) return bad('a number');
      if (def.integer && !Number.isInteger(v)) return bad('a whole number');
      return v < def.min || v > def.max ? bad(`from ${def.min} to ${def.max}`) : null;
    case 'bool':
      return typeof v === 'boolean' ? null : bad('true or false');
    case 'select':
      return def.options.some((o) => o.value === v) ? null : bad(`one of ${def.options.map((o) => o.value).join(', ')}`);
    case 'text':
      if (typeof v !== 'string') return bad('text');
      return v.length > def.maxLength ? `"${def.label}" is longer than ${def.maxLength} characters` : null;
    case 'flags': {
      if (!Array.isArray(v)) return bad('a list');
      const unknown = v.find((x) => !def.options.some((o) => o.value === x));
      if (unknown !== undefined) return `"${def.label}" has the unknown entry ${shown(unknown)}`;
      return new Set(v).size === v.length ? null : `"${def.label}" has the same entry twice`;
    }
  }
}

/** Which inputs are chosen for a run. */
export interface ChosenInputs {
  cloud: boolean;
  mesh: boolean;
}

/** What stops one step from running (its settings, a missing input), or null. */
export function stepProblem(step: PipeStep, inputs: ChosenInputs): string | null {
  for (const def of pipeOp(step.op).params) {
    if (!paramApplies(def, step.params)) continue;
    const v = step.params[def.id];
    const problem = paramProblem(def, v);
    if (problem) return problem;
    if (def.type === 'text' && (v as string).trim() === '') return `"${def.label}" is empty`;
    if (def.type === 'flags' && (v as string[]).length === 0) return `Choose at least one entry in "${def.label}"`;
  }
  const need = stepNeeds(step);
  if (need === 'cloud' && !inputs.cloud) return 'Choose a reference cloud';
  if (need === 'mesh' && !inputs.mesh) return 'Choose a reference mesh';
  return null;
}

/** The text of a `.cnori-pipe` file. Every setting is written, so later default changes do not alter it. */
export function serializeRecipe(recipe: Recipe): string {
  return `${JSON.stringify(
    {
      format: PIPE_FORMAT,
      version: PIPE_VERSION,
      name: recipe.name,
      ...(recipe.description ? { description: recipe.description } : {}),
      steps: recipe.steps.map((s) => ({ op: s.op, enabled: s.enabled, params: s.params })),
    },
    null,
    2
  )}\n`;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function parseStep(raw: unknown, index: number): PipeStep {
  const at = `Step ${index + 1}`;
  if (!isObject(raw)) throw new RecipeError(`${at} is damaged: it is not a step.`);
  if (typeof raw.op !== 'string') throw new RecipeError(`${at} does not say which operation it is.`);
  const def = OPS_BY_ID.get(raw.op);
  if (!def) throw new RecipeError(`${at} uses the operation ${shown(raw.op)}, which this version does not have.`);
  const where = `${at} (${def.label})`;
  if (raw.enabled !== undefined && typeof raw.enabled !== 'boolean') {
    throw new RecipeError(`${where}: "enabled" must be true or false.`);
  }
  const given = raw.params ?? {};
  if (!isObject(given)) throw new RecipeError(`${where}: its settings are damaged.`);
  for (const key of Object.keys(given)) {
    if (!def.params.some((p) => p.id === key)) {
      throw new RecipeError(`${where} has the setting ${shown(key)}, which this version does not have.`);
    }
  }
  const params: StepParams = {};
  for (const p of def.params) {
    const v = Object.hasOwn(given, p.id) ? given[p.id] : p.default;
    const problem = paramProblem(p, v);
    if (problem) throw new RecipeError(`${where}: ${problem}.`);
    params[p.id] = copyValue(v as ParamValue);
  }
  return { id: newStepId(), op: def.id, enabled: raw.enabled ?? true, params };
}

/** Reads and fully checks a recipe file. Throws `RecipeError`; never returns a partly read recipe. */
export function parseRecipe(text: string): Recipe {
  if (text.length > MAX_PIPE_BYTES) throw new RecipeError('This file is too large to be a recipe.');
  let raw: unknown;
  try {
    raw = JSON.parse(text.replace(/^\uFEFF/, ''));
  } catch {
    throw new RecipeError('This file is not a recipe, or it is damaged (it cannot be read as JSON).');
  }
  if (!isObject(raw) || raw.format !== PIPE_FORMAT) throw new RecipeError('This file is not a ComparaNori recipe.');
  if (typeof raw.version !== 'number' || !Number.isInteger(raw.version) || raw.version < 1) {
    throw new RecipeError('This recipe is damaged: it has no valid version number.');
  }
  if (raw.version > PIPE_VERSION) {
    throw new RecipeError('This recipe was made with a newer version of ComparaNori. Update the app to use it.');
  }
  if (typeof raw.name !== 'string' || raw.name.length > MAX_NAME_LENGTH) {
    throw new RecipeError('This recipe is damaged: its name is missing or too long.');
  }
  if (raw.description !== undefined && (typeof raw.description !== 'string' || raw.description.length > MAX_DESCRIPTION_LENGTH)) {
    throw new RecipeError('This recipe is damaged: its description is not valid.');
  }
  if (!Array.isArray(raw.steps)) throw new RecipeError('This recipe is damaged: it has no list of steps.');
  if (raw.steps.length > MAX_PIPE_STEPS) {
    throw new RecipeError(`This recipe has ${raw.steps.length} steps; at most ${MAX_PIPE_STEPS} are supported.`);
  }
  return { name: raw.name.trim() || 'Recipe', description: raw.description ?? '', steps: raw.steps.map(parseStep) };
}
