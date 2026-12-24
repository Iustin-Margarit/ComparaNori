/**
 * Phase 8.1: runs the recipe of the Pipeline panel on scene clouds.
 *
 * One run is one job and one undo step. The clouds it starts from are never changed; nothing is added
 * to the scene until every step is done, so a failed or cancelled run leaves the scene as it was (the
 * steps that did finish are kept for the next run).
 */
import { alignmentAdvice } from '@shared/assistant/advice';
import { CANCELLED_ERROR_PREFIX, ENGINE_RESTARTED_ERROR_PREFIX, ENGINE_UNAVAILABLE_ERROR_PREFIX } from '@shared/engineProtocol';
import type { CloudSummary, LabeledPoint, OctreeMeta } from '@shared/ipc';
import { cloudSaveFileName } from '@shared/appIdentity';
import {
  PIPE_EXT,
  RecipeError,
  emptyRecipe,
  parseRecipe,
  pipeOp,
  serializeRecipe,
  stepNeeds,
  stepProblem,
  type PipeStep,
  type Recipe,
} from '@shared/pipeline/recipe';
import {
  filterFields,
  inputKey,
  isPassThrough,
  runPipeline,
  stepKey,
  stepTitle,
  type AlignmentFit,
  type PipeCloud,
  type PipeCloudInput,
  type PipeMeshInput,
  type StepResult,
} from '@shared/pipeline/runner';
import { savedNote, undoStepAction } from '@ui/feedback';
import { jobApi } from '@ui/actions/jobApi';
import { runInUndoGroup } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { isLostItem } from '@ui/stores/lostItems';
import { PipelineCache } from '@ui/stores/pipelineCache';
import { usePipelineStore, type MountedResult, type PipelineState } from '@ui/stores/pipelineStore';
import { hasUnbakedTransform, shownTransform, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';

type Entities = Record<string, SceneEntity>;
type CloudEntity = SceneEntity & { cloudId: number; cloudSummary: CloudSummary };

/** Share of the computer's memory that results kept for the next run may take. */
const CACHE_RAM_SHARE = 0.25;

const cache = new PipelineCache(undefined, () => usePipelineStore.setState((s) => ({ cacheRevision: s.cacheRevision + 1 })));
/** The scene cloud the kept results come from; they are dropped when it leaves the scene. */
let cacheInputId: string | null = null;

/** Starts keeping results alive between runs. Call once at startup, after the native-resource collector. */
export function installPipeline(): () => void {
  const unregister = cache.register();
  const unsubscribe = useSceneStore.subscribe((s, prev) => {
    if (s.entities !== prev.entities) dropResultsOfDeletedInput();
  });
  return () => {
    unsubscribe();
    cache.clear();
    unregister();
    cacheInputId = null;
  };
}

/** Not during a run: it works on kept results, and goes on when its input is deleted. */
function dropResultsOfDeletedInput(): void {
  if (cacheInputId === null || usePipelineStore.getState().running || useSceneStore.getState().entities[cacheInputId]) return;
  cacheInputId = null;
  cache.clear();
}

// -------------------------------------------------------------------------------------------------
// Inputs
// -------------------------------------------------------------------------------------------------

const isUsableCloud = (e: SceneEntity | undefined): e is CloudEntity =>
  e?.kind === 'pointcloud' && e.cloudId !== null && e.cloudSummary !== null && !isLostItem(e);

/** Clouds a recipe can use: in memory, hidden ones too (a run hides its input). */
export const pipelineClouds = (entities: Entities): CloudEntity[] => Object.values(entities).filter(isUsableCloud);
export const pipelineMeshes = (entities: Entities): SceneEntity[] =>
  Object.values(entities).filter((e) => e.kind === 'mesh' && e.meshId != null && !isLostItem(e));

export interface PipelineInputs {
  input: CloudEntity | null;
  refCloud: CloudEntity | null;
  refMesh: SceneEntity | null;
}

const onlyOne = <T>(items: readonly T[]): T | null => (items.length === 1 ? items[0] : null);

/**
 * What the recipe runs on: what the user chose, else the only possible answer (the selected cloud, the
 * one other cloud, the one mesh). With several candidates nothing is guessed.
 */
export function resolvePipelineInputs(
  entities: Entities,
  selectedIds: readonly string[],
  chosen: Pick<PipelineState, 'inputId' | 'refCloudId' | 'refMeshId'>
): PipelineInputs {
  const clouds = pipelineClouds(entities);
  const meshes = pipelineMeshes(entities);
  const byId = <T extends SceneEntity>(list: readonly T[], id: string | null): T | null => list.find((e) => e.id === id) ?? null;
  const input = byId(clouds, chosen.inputId) ?? onlyOne(clouds.filter((c) => selectedIds.includes(c.id))) ?? onlyOne(clouds);
  const others = clouds.filter((c) => c.id !== input?.id);
  return {
    input,
    refCloud: byId(others, chosen.refCloudId) ?? (input ? onlyOne(others) : null),
    refMesh: byId(meshes, chosen.refMeshId) ?? onlyOne(meshes),
  };
}

const cloudInput = (e: CloudEntity): PipeCloudInput => ({
  cloudId: e.cloudId,
  version: e.cloudSummary.version,
  name: e.name,
  shown: shownTransform(e),
});

const meshInput = (e: SceneEntity): PipeMeshInput => ({ meshId: e.meshId!, name: e.name, shown: shownTransform(e) });

// -------------------------------------------------------------------------------------------------
// Plan: what each card says
// -------------------------------------------------------------------------------------------------

export type StepPlan =
  | { state: 'off' }
  | { state: 'problem'; text: string }
  | { state: 'failed'; text: string }
  | { state: 'running' }
  | { state: 'ready'; text: string; fit?: AlignmentFit }
  | { state: 'waiting' };

/** The state of every step's card: its result is there, it will run, or what stops it. */
export function planPipeline(
  s: Pick<PipelineState, 'recipe' | 'runningStepId' | 'failure' | 'written'>,
  inputs: PipelineInputs
): Record<string, StepPlan> {
  const chosen = { cloud: inputs.refCloud !== null, mesh: inputs.refMesh !== null };
  const refCloud = inputs.refCloud && cloudInput(inputs.refCloud);
  const refMesh = inputs.refMesh && meshInput(inputs.refMesh);
  let key = inputs.input ? inputKey(cloudInput(inputs.input)) : null;
  const plan: Record<string, StepPlan> = {};
  for (const step of s.recipe.steps) {
    if (!step.enabled) {
      plan[step.id] = { state: 'off' };
      continue;
    }
    const problem = stepProblem(step, chosen);
    const resultKey = key === null || problem ? null : stepKey(key, step, refCloud, refMesh);
    const written = s.written[step.id];
    const result = resultKey === null ? undefined : cache.peek(resultKey);
    const text = resultKey === null ? undefined : step.op === 'export' ? (written?.key === resultKey ? written.text : undefined) : result?.text;
    plan[step.id] =
      s.runningStepId === step.id
        ? { state: 'running' }
        : s.failure?.stepId === step.id
          ? { state: 'failed', text: s.failure.error }
          : problem
            ? { state: 'problem', text: problem }
            : text !== undefined
              ? { state: 'ready', text, ...(result?.fit ? { fit: result.fit } : {}) }
              : { state: 'waiting' };
    if (!isPassThrough(step)) key = resultKey;
  }
  return plan;
}

/** The scalar fields a step can use: those of the input and those the steps before it are known to add. */
export function fieldsBefore(recipe: Recipe, inputs: PipelineInputs, stepId: string): string[] {
  if (!inputs.input) return ['Z'];
  const refCloud = inputs.refCloud && cloudInput(inputs.refCloud);
  const refMesh = inputs.refMesh && meshInput(inputs.refMesh);
  let key = inputKey(cloudInput(inputs.input));
  const fields = new Set(filterFields(inputs.input.cloudSummary));
  for (const step of recipe.steps) {
    if (step.id === stepId) break;
    if (!step.enabled || isPassThrough(step)) continue;
    key = stepKey(key, step, refCloud, refMesh);
    const summary = cache.peek(key)?.cloud?.summary;
    if (summary) for (const f of filterFields(summary)) fields.add(f);
    if (step.op === 'calculator') fields.add((step.params.output as string).trim());
  }
  return [...fields].filter(Boolean);
}

/** Why the recipe cannot run now, or ''. */
export function pipelineBlockReason(recipe: Recipe, inputs: PipelineInputs): string {
  const steps = recipe.steps.filter((s) => s.enabled);
  if (steps.length === 0) return recipe.steps.length === 0 ? 'Add a step first.' : 'Every step is switched off.';
  if (!inputs.input) return 'Choose the cloud to run on.';
  const chosen = { cloud: inputs.refCloud !== null, mesh: inputs.refMesh !== null };
  for (const step of steps) {
    const problem = stepProblem(step, chosen);
    if (problem) return `${stepTitle(recipe.steps, step)}: ${problem}.`;
  }
  return '';
}

// -------------------------------------------------------------------------------------------------
// Export targets
// -------------------------------------------------------------------------------------------------

/** `scan.laz` + "Clean a scan" → "scan - Clean a scan". */
export function pipelineResultName(inputName: string, recipeName: string): string {
  const base = cloudSaveFileName(inputName, 'x').slice(0, -2);
  return `${base} - ${recipeName === emptyRecipe().name ? 'processed' : recipeName}`;
}

/** The file chosen for an export step, while it still fits the step's format and the input cloud. */
export function currentExportTarget(s: Pick<PipelineState, 'exportTargets'>, step: PipeStep, inputId: string | null): string | null {
  const t = s.exportTargets[step.id];
  return t && t.format === step.params.format && t.inputId === inputId ? t.path : null;
}

/** Asks where an export step saves. False when the dialog was closed. */
export async function chooseExportTargetAction(step: PipeStep, input: SceneEntity): Promise<boolean> {
  const format = step.params.format as string;
  const name = cloudSaveFileName(pipelineResultName(input.name, usePipelineStore.getState().recipe.name), format);
  const path = await window.cnori.saveGisDialog(name, 'cloud');
  if (!path) return false;
  usePipelineStore.setState((s) => ({
    exportTargets: { ...s.exportTargets, [step.id]: { path, format, inputId: input.id } },
  }));
  return true;
}

// -------------------------------------------------------------------------------------------------
// Run
// -------------------------------------------------------------------------------------------------

interface BuiltResult {
  name: string;
  cloud: CloudSummary;
  field: string | null;
  meta: OctreeMeta;
  labels: LabeledPoint[];
}

/** A result nobody touched since the run added it: same data, same name, same place. */
function isUntouched(m: MountedResult): boolean {
  const e = useSceneStore.getState().entities[m.entityId];
  return !!e && e.name === m.name && e.cloudId === m.cloudId && e.cloudSummary?.version === m.version && !hasUnbakedTransform(e);
}

/** Adds the results next to the input, in place of the last run's, and hides the input: one undo step. */
function mountResults(label: string, input: SceneEntity, built: readonly BuiltResult[]): void {
  const { lastResult, replaceLast } = usePipelineStore.getState();
  const entities = runInUndoGroup(label, () => {
    const scene = useSceneStore.getState();
    if (replaceLast && lastResult?.inputId === input.id) {
      scene.removeEntities(lastResult.entities.filter(isUntouched).map((m) => m.entityId));
    }
    const now = useSceneStore.getState().entities[input.id];
    // Last one first, so the main result ends up selected.
    const mounted = [...built].reverse().map((b): MountedResult => {
      const entityId = scene.addPointCloudEntity({
        name: b.name,
        cloudId: b.cloud.id,
        octreeMeta: b.meta,
        cloudSummary: b.cloud,
        labels: b.labels,
        parentId: now?.parentId ?? null,
        recordUndo: true,
      });
      if (b.field !== null) {
        const { scalarMin, scalarMax } = b.meta;
        scene.updateCloudDisplay(
          entityId,
          {
            colorMode: 'scalar',
            colorRamp: 'turbo',
            scalarDisplayMin: scalarMin,
            scalarDisplayMax: scalarMax > scalarMin ? scalarMax : scalarMin + 1,
          },
          false
        );
      }
      return { entityId, name: b.name, cloudId: b.cloud.id, version: b.cloud.version };
    });
    if (now?.visible) scene.toggleVisibility(input.id);
    return mounted;
  });
  usePipelineStore.setState({ lastResult: { inputId: input.id, entities } });
}

/** Runs the recipe. False when it did not run to the end. */
export async function runPipelineAction(): Promise<boolean> {
  const store = usePipelineStore;
  if (store.getState().running) return false;
  const scene = useSceneStore.getState();
  const inputs = resolvePipelineInputs(scene.entities, scene.selectedIds, store.getState());
  const recipe = structuredClone(store.getState().recipe);
  const blocked = pipelineBlockReason(recipe, inputs);
  if (blocked || !inputs.input) {
    scene.log('warn', blocked);
    return false;
  }
  const { input } = inputs;
  const steps = recipe.steps.filter((s) => s.enabled);
  const uses = (kind: 'cloud' | 'mesh'): boolean => steps.some((s) => stepNeeds(s) === kind);

  // From here on the choice stands, although the run adds clouds and changes the selection.
  store.setState({
    running: true,
    failure: null,
    inputId: input.id,
    ...(uses('cloud') ? { refCloudId: inputs.refCloud!.id } : {}),
    ...(uses('mesh') ? { refMeshId: inputs.refMesh!.id } : {}),
  });
  let jid: string | null = null;
  let failedStep: PipeStep | null = null;
  const generation = cache.generation;
  const jobs = useJobStore.getState();
  try {
    const paths = new Map<string, string>();
    for (const step of steps.filter((s) => s.op === 'export')) {
      if (!currentExportTarget(store.getState(), step, input.id) && !(await chooseExportTargetAction(step, input))) return false;
      const path = currentExportTarget(store.getState(), step, input.id)!;
      if ([...paths.values()].some((p) => p.toLowerCase() === path.toLowerCase())) {
        scene.log('warn', `Two steps would save to ${path}. Choose another file for one of them.`);
        return false;
      }
      paths.set(step.id, path);
    }

    const place = cloudInput(input);
    cacheInputId = input.id;
    cache.keepOnly(inputKey(place));
    const ram = (await window.cnori.getSystemInfo().catch(() => null))?.totalRamBytes;
    if (ram) cache.setBudget(ram * CACHE_RAM_SHARE);

    const jobId = (jid = jobs.startJob(`${recipe.name}: ${input.name}`, 'Preparing'));
    store.setState({ jobId });
    const checkCancelled = (): void => {
      if (useJobStore.getState().jobs.find((j) => j.id === jobId)?.status !== 'running') {
        throw new Error(`${CANCELLED_ERROR_PREFIX}The recipe was stopped`);
      }
    };
    let prevKey = inputKey(place);
    const refCloud = inputs.refCloud && cloudInput(inputs.refCloud);
    const refMesh = inputs.refMesh && meshInput(inputs.refMesh);
    const texts: string[] = [];
    let doubtful = false;
    const res = await runPipeline({
      steps,
      input: place,
      refCloud,
      refMesh,
      // Steps fill 0–90 % of the bar, preparing the result for display the rest.
      engine: (from, to) => jobApi(jobId, from * 0.9, to * 0.9),
      cache,
      exportPath: (step) => paths.get(step.id)!,
      checkCancelled,
      onStep: (step, status, i, total) => {
        if (status.state === 'running') {
          store.setState({ runningStepId: step.id });
          jobs.updateJob(jobId, { step: { index: i + 1, total }, stage: 'Working' });
        } else if (status.state === 'failed') {
          failedStep = step;
        } else {
          const key = stepKey(prevKey, step, refCloud, refMesh);
          const { text, fit } = status.result;
          if (fit && alignmentAdvice(fit)) doubtful = true;
          if (step.op === 'export') store.setState((s) => ({ written: { ...s.written, [step.id]: { key, text } } }));
          if (!isPassThrough(step)) prevKey = key;
          store.setState({ runningStepId: null });
          texts.push(text);
          scene.log('info', `${stepTitle(recipe.steps, step)}: ${text}${status.reused ? ' (reused)' : ''}`, { quiet: true });
        }
      },
    });

    // The scene gets its own copies: editing them must not change what the next run reuses.
    const name = pipelineResultName(input.name, recipe.name);
    const outputs: Array<PipeCloud & { name: string }> = [
      ...(steps.every(isPassThrough) ? [] : [{ ...res.final, name }]),
      ...res.extras.map((e: StepResult['extras'][number]) => ({ ...e, name: `${name} (${e.suffix})` })),
    ];
    const built: BuiltResult[] = [];
    for (const [i, out] of outputs.entries()) {
      checkCancelled();
      const api = jobApi(jobId, 0.9 + (0.1 * i) / outputs.length, 0.9 + (0.1 * (i + 1)) / outputs.length);
      const cloud = await api.cloneCloud(out.summary.id, out.name);
      const field = out.field !== null && cloud.scalarFieldNames.includes(out.field) ? out.field : null;
      const { meta } = await api.buildOctree(cloud.id, field === null ? {} : { scalarField: field });
      built.push({ name: out.name, cloud, field, meta, labels: cloud.hasLabels ? await api.getCloudLabels(cloud.id) : [] });
    }
    checkCancelled();
    if (built.length > 0) mountResults(recipe.name, input, built);
    const undo = built.length > 0 ? undoStepAction() : undefined;
    jobs.finishJob(jobId);

    const lastFile = res.exported.at(-1);
    scene.log(doubtful ? 'warn' : 'ok', `Recipe "${recipe.name}" on ${input.name}: ${res.ran} steps run, ${res.reused} reused. ${texts.at(-1) ?? ''}`, {
      ...(lastFile && !undo ? savedNote(lastFile.path) : {
            title: doubtful ? `${recipe.name} is done, but the alignment is probably wrong` : `${recipe.name} is done`,
            message: doubtful ? 'Look at the clouds in the 3D view before you use the numbers. The ICP step says more.' : texts.at(-1),
          }),
      ...(undo ? { action: undo } : {}),
      key: 'pipeline-run', // the note of an earlier run offers an undo that is no longer the last step
    });
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes(ENGINE_RESTARTED_ERROR_PREFIX.trim()) || msg.includes(ENGINE_UNAVAILABLE_ERROR_PREFIX.trim())) {
      cache.suspendSince(generation);
    }
    if (jid !== null) jobs.failJob(jid, msg);
    const cancelled = jid !== null && useJobStore.getState().jobs.find((j) => j.id === jid)?.status === 'cancelled';
    const step = failedStep as PipeStep | null;
    if (step && !cancelled) store.setState({ failure: { stepId: step.id, error: msg } });
    scene.log('error', `${step ? stepTitle(recipe.steps, step) : recipe.name} failed: ${msg}`);
    return false;
  } finally {
    store.setState({ running: false, jobId: null, runningStepId: null });
    dropResultsOfDeletedInput();
  }
}

// -------------------------------------------------------------------------------------------------
// The recipe: files, ready-made ones, steps
// -------------------------------------------------------------------------------------------------

/** Puts `recipe` in the panel; the notification brings the one it replaces back. */
export function loadRecipeAction(
  recipe: Recipe,
  title: string,
  chosen: Partial<Pick<PipelineState, 'inputId' | 'refCloudId' | 'refMeshId'>> = {}
): void {
  const store = usePipelineStore.getState();
  if (store.running) return;
  const { recipe: before, inputId, refCloudId, refMeshId } = store;
  store.setRecipe(recipe);
  store.setInputs(chosen);
  // Another recipe: its result comes next to the last one, not in its place.
  usePipelineStore.setState({ lastResult: null });
  const { log } = useSceneStore.getState();
  log('info', title, {
    title,
    key: 'pipeline-recipe',
    ...(before.steps.length > 0 ? { action: { label: 'Undo', onClick: () => usePipelineStore.setState({ recipe: before, inputId, refCloudId, refMeshId, failure: null }) } } : {}),
  });
}

/** Removes a step; the notification puts it back where it was. */
export function removeStepAction(id: string): void {
  const store = usePipelineStore.getState();
  const index = store.recipe.steps.findIndex((s) => s.id === id);
  if (index < 0 || store.running) return;
  const step = store.recipe.steps[index];
  store.removeStep(id);
  const title = `Removed step ${index + 1}: ${pipeOp(step.op).label}`;
  useSceneStore.getState().log('info', title, {
    title,
    key: 'pipeline-step',
    action: { label: 'Undo', onClick: () => usePipelineStore.getState().insertStep(step, index) },
  });
}

const recipeFileName = (filePath: string): string => (filePath.split(/[\\/]/).pop() ?? '').replace(new RegExp(`\\.${PIPE_EXT}$`, 'i'), '');
/** A recipe nobody named takes the name of its file. */
const named = (recipe: Recipe, filePath: string): Recipe =>
  recipe.name === emptyRecipe().name && recipeFileName(filePath) ? { ...recipe, name: recipeFileName(filePath) } : recipe;

export async function savePipelineAction(): Promise<void> {
  const { recipe } = usePipelineStore.getState();
  const { log } = useSceneStore.getState();
  try {
    const filePath = await window.cnori.savePipelineFile(recipe.name, serializeRecipe(recipe));
    if (!filePath) return;
    usePipelineStore.getState().setRecipeInfo({ name: named(recipe, filePath).name });
    log('ok', `Saved recipe -> ${filePath}`, savedNote(filePath));
  } catch (err) {
    log('error', `Saving the recipe failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export async function openPipelineAction(): Promise<void> {
  try {
    const file = await window.cnori.openPipelineFile();
    if (!file) return;
    if (file.text === null) throw new RecipeError('This file is too large to be a recipe.');
    const recipe = named(parseRecipe(file.text), file.filePath);
    loadRecipeAction(recipe, `Opened recipe ${recipe.name}`);
  } catch (err) {
    useSceneStore.getState().log('error', `Opening the recipe failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export const hasPipelineResults = (): boolean => cache.size > 0;

/** Forgets the kept results and frees their memory. */
export function clearPipelineResultsAction(): void {
  if (!usePipelineStore.getState().running) cache.clear();
}
