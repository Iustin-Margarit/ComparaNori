/**
 * Phase 8.2: from a sentence to a recipe in the Pipeline panel, and advice on a recipe's settings.
 *
 * Nothing here runs a recipe or changes a cloud: the steps are shown, and the user presses Run. The
 * offline compiler answers first; the AI server is asked only when the user presses its button.
 */
import {
  adviseRecipe,
  alignmentAdvice,
  applyAdvice,
  type Advice,
  type CloudFacts,
} from '@shared/assistant/advice';
import { compileRequest, type CompiledRequest, type RequestScene } from '@shared/assistant/compile';
import { correctionRequest, modelRequest, parseModelAnswer, type CloudNumbers, type ModelRecipe } from '@shared/assistant/model';
import type { AssistantSettingsChange } from '@shared/assistant/settings';
import { RecipeError, emptyRecipe, pipeOp, type PipeStep, type StepParams } from '@shared/pipeline/recipe';
import { filterFields } from '@shared/pipeline/runner';
import { jobApi } from '@ui/actions/jobApi';
import {
  loadRecipeAction,
  pipelineClouds,
  pipelineMeshes,
  resolvePipelineInputs,
  type PipelineInputs,
  type StepPlan,
} from '@ui/actions/pipelineActions';
import { focusDockPanel } from '@ui/dockApi';
import { useAssistantStore } from '@ui/stores/assistantStore';
import { useJobStore } from '@ui/stores/jobStore';
import { usePipelineStore } from '@ui/stores/pipelineStore';
import { shownTransform, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { hideTip, useTutorialStore } from '@ui/stores/tutorialStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';

type CloudEntity = NonNullable<PipelineInputs['input']>;

export function requestScene(entities: Record<string, SceneEntity>, currentId: string | null = null): RequestScene {
  return {
    clouds: pipelineClouds(entities).map((e) => ({ id: e.id, name: e.name, fields: filterFields(e.cloudSummary), points: e.cloudSummary.pointCount })),
    meshes: pipelineMeshes(entities).map((e) => ({ id: e.id, name: e.name })),
    currentId,
  };
}

/** "Remove noise → Find ground → Distance to cloud (C2C)" */
export const stepList = (steps: readonly PipeStep[]): string => steps.map((s) => pipeOp(s.op).label).join(' → ');

const currentInputs = (): PipelineInputs => {
  const { entities, selectedIds } = useSceneStore.getState();
  return resolvePipelineInputs(entities, selectedIds, usePipelineStore.getState());
};

/** Something was selected after the panel's cloud was last chosen. */
let selectedSince = true;
usePipelineStore.subscribe((s, prev) => {
  if (s.inputId !== prev.inputId) selectedSince = false;
});
useSceneStore.subscribe((s, prev) => {
  if (s.selectedIds.join() !== prev.selectedIds.join()) selectedSince = true;
});

/**
 * The cloud a sentence without a name is about: the selected one, as for every tool. After a run that
 * is the result, so "now compute normals" goes on from there. A cloud picked in the panel counts until
 * another one is selected.
 */
function currentCloudId(): string | null {
  const { entities, selectedIds } = useSceneStore.getState();
  const selected = pipelineClouds(entities).filter((c) => selectedIds.includes(c.id));
  return selectedSince && selected.length === 1 ? selected[0].id : currentInputs().input?.id ?? null;
}

// -------------------------------------------------------------------------------------------------
// Measuring and advice
// -------------------------------------------------------------------------------------------------

const spacingKey = (e: CloudEntity): string => `${e.cloudId}@${e.cloudSummary.version}`;

/** What is known of a cloud as the scene shows it; spacing 0 = not measured. */
export function cloudFacts(e: CloudEntity, spacing: Readonly<Record<string, number>>): CloudFacts {
  const { localBounds: b, globalShift: g, pointCount } = e.cloudSummary;
  const m = shownTransform(e);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const x of [b.minX, b.maxX]) for (const y of [b.minY, b.maxY]) for (const z of [b.minZ, b.maxZ]) {
    for (let i = 0; i < 3; ++i) {
      const v = (m ? m[i * 4] * x + m[i * 4 + 1] * y + m[i * 4 + 2] * z + m[i * 4 + 3] : [x, y, z][i]) + g[i];
      min[i] = Math.min(min[i], v);
      max[i] = Math.max(max[i], v);
    }
  }
  const scale = m ? Math.hypot(m[0], m[4], m[8]) : 1;
  return { pointCount, bounds: [min[0], min[1], min[2], max[0], max[1], max[2]], spacing: (spacing[spacingKey(e)] ?? 0) * scale };
}

export function isMeasured(inputs: PipelineInputs, spacing: Readonly<Record<string, number>>): boolean {
  return inputs.input !== null && [inputs.input, inputs.refCloud].every((e) => !e || spacing[spacingKey(e)] !== undefined);
}

/** Advice for each step's card. */
export function pipelineAdvice(
  steps: readonly PipeStep[],
  inputs: PipelineInputs,
  spacing: Readonly<Record<string, number>>,
  plan: Readonly<Record<string, StepPlan>>
): Record<string, Advice[]> {
  const cloud = inputs.input && cloudFacts(inputs.input, spacing);
  const ref = inputs.refCloud && cloudFacts(inputs.refCloud, spacing);
  const out = adviseRecipe(steps, cloud, ref);
  for (const s of steps) {
    const p = plan[s.id];
    const bad = p?.state === 'ready' && p.fit ? alignmentAdvice(p.fit) : null;
    if (bad) out[s.id] = [...(out[s.id] ?? []), bad];
  }
  return out;
}

/** Measures the point spacing of the chosen clouds, once per version. False when it did not finish. */
export async function measureInputsAction(): Promise<boolean> {
  const store = useAssistantStore;
  const inputs = currentInputs();
  const todo = [inputs.input, inputs.refCloud].filter((e): e is CloudEntity => !!e && store.getState().spacing[spacingKey(e)] === undefined);
  if (todo.length === 0) return inputs.input !== null;
  if (store.getState().measuring) return false;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob('Check settings', 'Measuring the point spacing...');
  store.setState({ measuring: true });
  try {
    let elapsed = 0;
    for (const [i, e] of todo.entries()) {
      const dna = await jobApi(jid, i / todo.length, (i + 1) / todo.length).computeCloudDna(e.cloudId);
      elapsed += dna.elapsedMs;
      store.setState((s) => ({ spacing: { ...s.spacing, [spacingKey(e)]: dna.ok ? dna.spacingP50 : 0 } }));
    }
    jobs.finishJob(jid, elapsed);
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    if (useJobStore.getState().jobs.find((j) => j.id === jid)?.status === 'error') {
      useSceneStore.getState().log('error', `Checking the settings failed: ${msg}`);
    }
    return false;
  } finally {
    store.setState({ measuring: false });
  }
}

export function applyFixAction(stepId: string, params: StepParams): void {
  const store = usePipelineStore.getState();
  if (store.running) return;
  for (const [k, v] of Object.entries(params)) store.setStepParam(stepId, k, v);
}

// -------------------------------------------------------------------------------------------------
// From text to steps
// -------------------------------------------------------------------------------------------------

function chosenFrom(r: Pick<CompiledRequest, 'inputId' | 'refCloudId' | 'refMeshId'>) {
  let inputId = r.inputId ?? currentCloudId();
  // "align to Scan A" with Scan A selected: the other one is moved.
  if (r.inputId === null && inputId === r.refCloudId) inputId = null;
  return {
    inputId,
    ...(r.refCloudId ? { refCloudId: r.refCloudId } : {}),
    ...(r.refMeshId ? { refMeshId: r.refMeshId } : {}),
  };
}

/** Results are named after the recipe, so it says what was done. */
const recipeName = (steps: readonly PipeStep[]): string => {
  const labels = [...new Set(steps.filter((s) => s.op !== 'export').map((s) => pipeOp(s.op).label.replace(/ \(.*\)$/, '')))];
  return labels.length === 0 ? emptyRecipe().name : labels.length > 2 ? `${labels[0]} and ${labels.length - 1} more` : labels.join(', ');
};

/** Shows the steps, then fits settings nobody gave to the measured clouds, unless the user edits first. */
async function showSteps(name: string, steps: PipeStep[], given: CompiledRequest['given'], chosen: Parameters<typeof loadRecipeAction>[2]): Promise<void> {
  loadRecipeAction({ name, description: '', steps }, `Built a recipe with ${steps.length} step${steps.length === 1 ? '' : 's'}`, chosen);
  selectedSince = false;
  const shown = usePipelineStore.getState().recipe;
  if (!(await measureInputsAction())) return;
  if (usePipelineStore.getState().recipe !== shown || usePipelineStore.getState().running) return;
  const { input, refCloud } = currentInputs();
  const { spacing } = useAssistantStore.getState();
  const fitted = applyAdvice(steps, input && cloudFacts(input, spacing), refCloud && cloudFacts(refCloud, spacing), given);
  if (fitted.some((s, i) => s !== steps[i])) usePipelineStore.getState().setRecipe({ ...shown, steps: fitted });
}

/** Builds the recipe the text describes, offline. False when no step was found in it. */
export async function buildFromTextAction(text: string): Promise<boolean> {
  const request = text.trim();
  if (request === '' || usePipelineStore.getState().running) return false;
  const res = compileRequest(request, requestScene(useSceneStore.getState().entities, currentCloudId()));
  useAssistantStore.setState({
    text,
    reply: { request, steps: res.steps.length, notUnderstood: res.notUnderstood, notes: res.notes, note: '', failed: res.steps.length === 0 },
  });
  if (res.steps.length === 0) return false;
  await showSteps(recipeName(res.steps), res.steps, res.given, chosenFrom(res));
  return true;
}

export const DESCRIBE_FIELD_ID = 'pipe-describe';

/** Opens the Pipeline panel with the cursor in the box where steps are described. */
export function openDescribeAction(): void {
  useUiPrefsStore.getState().setDescribeTipSeen(); // it has been found
  hideTip();
  focusDockPanel('pipeline');
  let tries = 30; // from the next frame on: a closing menu gives the focus back, and the panel may still have to be mounted
  const focus = (): void => {
    const field = document.getElementById(DESCRIBE_FIELD_ID);
    if (field) field.focus();
    else if (--tries > 0) requestAnimationFrame(focus);
  };
  if (typeof document !== 'undefined') requestAnimationFrame(focus);
}

/**
 * Points once at the Pipeline button, after the first cloud was opened: nothing in an open workspace
 * says by itself that steps can be described in words. The tutorial says it too, so not next to that.
 */
export function installDescribeTip(live: () => boolean): () => void {
  const DELAY_MS = 1500; // first a look at the cloud
  let timer: ReturnType<typeof setTimeout> | null = null;
  const show = (): void => {
    timer = null;
    const prefs = useUiPrefsStore.getState();
    const { entities } = useSceneStore.getState();
    if (prefs.describeTipSeen || !live() || pipelineClouds(entities).length === 0 || useTutorialStore.getState().step !== null) return;
    prefs.setDescribeTipSeen();
    useTutorialStore.setState({ tip: true });
  };
  const off = useSceneStore.subscribe((s, prev) => {
    if (s.entities === prev.entities || timer !== null || useUiPrefsStore.getState().describeTipSeen) return;
    if (pipelineClouds(s.entities).length > 0) timer = setTimeout(show, DELAY_MS);
  });
  return () => {
    off();
    if (timer !== null) clearTimeout(timer);
  };
}

/** Ctrl+K: the panel opens with the steps in it. */
export async function buildFromPaletteAction(text: string): Promise<void> {
  openDescribeAction();
  await buildFromTextAction(text);
}

/** Electron puts its own words before an error of the main process. */
const plainError = (err: unknown): string =>
  (err instanceof Error ? err.message : String(err)).replace(/^Error invoking remote method '[^']*':\s*/, '').replace(/^\w*Error:\s*/, '');

/** Asks the AI server for the recipe. One wrong answer is sent back to be corrected. */
export async function askServerAction(text: string): Promise<boolean> {
  const store = useAssistantStore;
  const request = text.trim();
  if (request === '' || store.getState().asking || usePipelineStore.getState().running) return false;
  store.setState({ text, asking: true, reply: null });
  const fail = (note: string): false => {
    store.setState({ reply: { request, steps: 0, notUnderstood: [], notes: [], note, failed: true } });
    return false;
  };
  try {
    const { entities } = useSceneStore.getState();
    const { spacing } = store.getState();
    const numbers = Object.fromEntries(
      pipelineClouds(entities).map((e): [string, CloudNumbers] => {
        const f = cloudFacts(e, spacing);
        const [x0, y0, z0, x1, y1, z1] = f.bounds;
        return [e.id, { pointCount: f.pointCount, size: [x1 - x0, y1 - y0, z1 - z0], ...(f.spacing > 0 ? { spacing: f.spacing } : {}) }];
      })
    );
    const { messages, labels } = modelRequest(request, requestScene(entities), numbers);
    let answer = await window.cnori.askAssistant(messages);
    let res: ModelRecipe;
    try {
      res = parseModelAnswer(answer, labels);
    } catch (err) {
      if (!(err instanceof RecipeError)) throw err;
      answer = await window.cnori.askAssistant([...messages, ...correctionRequest(answer, err.message)]);
      res = parseModelAnswer(answer, labels);
    }
    const now = useSceneStore.getState().entities;
    if (usePipelineStore.getState().running || [res.inputId, res.refCloudId, res.refMeshId].some((id) => id !== null && !now[id])) {
      return fail('The workspace changed while the AI server was answering. Ask again.');
    }
    const { steps } = res.recipe;
    store.setState({ reply: { request, steps: steps.length, notUnderstood: [], notes: [], note: res.note, failed: steps.length === 0 } });
    if (steps.length === 0) return false;
    // Its settings stay as they are; the cards say when one does not fit.
    const given = Object.fromEntries(steps.map((s) => [s.id, Object.keys(s.params)]));
    store.setState({ asking: false });
    await showSteps(res.recipe.name, steps, given, chosenFrom(res));
    return true;
  } catch (err) {
    if (err instanceof RecipeError) return fail(`The AI server's answer is not a valid recipe: ${err.message}`);
    const note = plainError(err);
    return note === 'Cancelled' ? false : fail(note);
  } finally {
    store.setState({ asking: false });
  }
}

export const cancelServerAction = (): void => void window.cnori.cancelAssistant();

// -------------------------------------------------------------------------------------------------
// Settings of the AI server
// -------------------------------------------------------------------------------------------------

export async function loadServerSettings(): Promise<void> {
  try {
    useAssistantStore.setState({ server: await window.cnori.getAssistantSettings() });
  } catch {
    // The assistant stays off.
  }
}

/** Saves the settings; '' or what is wrong with them. */
export async function saveServerSettings(change: AssistantSettingsChange): Promise<string> {
  try {
    useAssistantStore.setState({ server: await window.cnori.setAssistantSettings(change) });
    return '';
  } catch (err) {
    return plainError(err);
  }
}

/** Asks the server for one word; '' when it answers, else what went wrong. */
export async function testServer(): Promise<string> {
  try {
    await window.cnori.askAssistant([{ role: 'user', content: 'Answer with the word OK.' }]);
    return '';
  } catch (err) {
    return plainError(err);
  }
}
