/** Phase 8.1 step 1: the `.cnori-pipe` recipe format and its checks. */
import { describe, expect, it } from 'vitest';
import {
  MAX_PIPE_BYTES,
  MAX_PIPE_STEPS,
  PIPE_OPS,
  RecipeError,
  defaultParams,
  effectiveParams,
  makeStep,
  parseRecipe,
  serializeRecipe,
  stepNeeds,
  stepProblem,
  type Recipe,
} from '@shared/pipeline/recipe';

const ALL = { cloud: true, mesh: true };
const contents = (r: Recipe) => ({ ...r, steps: r.steps.map(({ op, enabled, params }) => ({ op, enabled, params })) });
const file = (over: Record<string, unknown>): string =>
  JSON.stringify({ format: 'cnori-pipe', version: 1, name: 'Test', steps: [], ...over });
const refusal = (text: string): string => {
  try {
    parseRecipe(text);
  } catch (err) {
    expect(err).toBeInstanceOf(RecipeError);
    return (err as Error).message;
  }
  throw new Error('the file was accepted');
};

describe('8.1 recipe format', () => {
  it('round-trips a recipe with every operation, changed settings and a switched-off step', () => {
    const recipe: Recipe = {
      name: 'Tot ce știm · 点云',
      description: 'line 1\nline 2',
      steps: PIPE_OPS.map((o) => makeStep(o.id)),
    };
    recipe.steps[0].params.minDistance = 0.123456789;
    recipe.steps[1].enabled = false;
    recipe.steps.find((s) => s.op === 'features')!.params.features = ['PCA1', 'ROUGHNESS'];
    const back = parseRecipe(serializeRecipe(recipe));
    expect(contents(back)).toEqual(contents(recipe));
    expect(new Set(back.steps.map((s) => s.id)).size).toBe(PIPE_OPS.length);
  });

  it('has defaults that are valid for every operation, and runnable once the inputs are chosen', () => {
    for (const op of PIPE_OPS) expect([op.id, stepProblem(makeStep(op.id), ALL)]).toEqual([op.id, null]);
  });

  it('gives each step its own copy of list settings', () => {
    (defaultParams('features').features as string[]).push('PCA2');
    expect(defaultParams('features').features).toEqual(['ROUGHNESS']);
  });

  it('fills settings a file leaves out, and accepts a byte-order mark', () => {
    const r = parseRecipe(`\uFEFF${file({ steps: [{ op: 'noise', params: { k: 12 } }] })}`);
    expect(r.steps[0]).toMatchObject({ op: 'noise', enabled: true, params: { method: 'sor', k: 12, nSigma: 1 } });
  });

  it('refuses files that are not recipes, damaged or from a newer version', () => {
    expect(refusal('')).toMatch(/cannot be read/);
    expect(refusal(serializeRecipe({ name: 'x', description: '', steps: [makeStep('icp')] }).slice(0, -20))).toMatch(/damaged/);
    for (const other of ['[]', 'null', '3', '{"format":"geojson"}']) expect(refusal(other)).toMatch(/not a ComparaNori recipe/);
    expect(refusal(file({ version: 2 }))).toMatch(/newer version/);
    for (const version of [0, 1.5, '1', undefined]) expect(refusal(file({ version }))).toMatch(/version number/);
    expect(refusal(file({ name: 5 }))).toMatch(/name/);
    expect(refusal(file({ description: 5 }))).toMatch(/description/);
    expect(refusal(file({ steps: {} }))).toMatch(/list of steps/);
    expect(refusal(file({ steps: Array.from({ length: MAX_PIPE_STEPS + 1 }, () => ({ op: 'merge' })) }))).toMatch(/at most 64/);
    expect(refusal(' '.repeat(MAX_PIPE_BYTES + 1))).toMatch(/too large/);
  });

  it('names the step and the setting that is wrong', () => {
    const steps = (bad: unknown) => file({ steps: [{ op: 'merge' }, bad] });
    expect(refusal(steps(null))).toMatch(/^Step 2 is damaged/);
    expect(refusal(steps({}))).toMatch(/^Step 2 does not say/);
    expect(refusal(steps({ op: 'teleport' }))).toMatch(/^Step 2 uses the operation "teleport"/);
    expect(refusal(steps({ op: 'constructor' }))).toMatch(/does not have/);
    expect(refusal(steps({ op: 'noise', enabled: 1 }))).toMatch(/^Step 2 \(Remove noise\): "enabled"/);
    expect(refusal(steps({ op: 'noise', params: [] }))).toMatch(/settings are damaged/);
    const setting = (op: string, params: unknown) => refusal(steps({ op, params }));
    expect(setting('noise', { k: 500 })).toBe('Step 2 (Remove noise): "Neighbors" must be from 1 to 128, not 500.');
    expect(setting('noise', { k: 2.5 })).toMatch(/whole number/);
    expect(setting('noise', { k: '6' })).toMatch(/a number, not "6"/);
    expect(setting('noise', { k: null })).toMatch(/a number, not null/);
    expect(setting('noise', { method: 'magic' })).toMatch(/one of sor, ror/);
    expect(setting('noise', { kk: 5 })).toMatch(/setting "kk"/);
    expect(setting('noise', { toString: 5 })).toMatch(/setting "toString"/);
    expect(setting('c2m', { signedDistance: 'yes' })).toMatch(/true or false/);
    expect(setting('calculator', { output: 'x'.repeat(65) })).toMatch(/longer than 64/);
    expect(setting('features', { features: ['ROUGHNESS', 'CHARM'] })).toMatch(/"CHARM"/);
    expect(setting('features', { features: ['PCA1', 'PCA1'] })).toMatch(/twice/);
  });

  it('says what a step still needs before it can run', () => {
    const none = { cloud: false, mesh: false };
    expect(stepProblem(makeStep('icp'), none)).toMatch(/reference cloud/);
    expect(stepProblem(makeStep('c2m'), { cloud: true, mesh: false })).toMatch(/reference mesh/);
    expect(stepNeeds(makeStep('volume'))).toBe('cloud');
    expect(stepProblem(makeStep('volume', { base: 'plane' }), none)).toBeNull();
    expect(stepProblem(makeStep('calculator', { expression: '  ' }), ALL)).toMatch(/empty/);
    expect(stepProblem(makeStep('features', { features: [] }), ALL)).toMatch(/at least one/);
    expect(stepProblem(makeStep('subsample', { minDistance: 0 }), ALL)).toMatch(/Min spacing/);
    // A setting that does not apply cannot stop the step.
    expect(stepProblem(makeStep('subsample', { mode: 'random', minDistance: 0 }), ALL)).toBeNull();
  });

  it('leaves settings without effect out of the ones that decide the result', () => {
    expect(effectiveParams(makeStep('noise', { method: 'duplicates', k: 99 }))).toEqual({ method: 'duplicates', epsilon: 0.001 });
  });
});
