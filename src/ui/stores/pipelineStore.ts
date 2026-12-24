/**
 * Phase 8.1: the recipe in the Pipeline panel and what it runs on.
 *
 * The recipe is a draft kept on this computer (localStorage) until it is saved to a file. The clouds,
 * the files to write and the results belong to the session only. What is up to date is not stored: the
 * panel asks the cache (`planPipeline`), so a card can never claim a result that is gone.
 */
import { create } from 'zustand';
import { emptyRecipe, makeStep, parseRecipe, serializeRecipe, MAX_PIPE_STEPS, type ParamValue, type PipeOpId, type PipeStep, type Recipe } from '@shared/pipeline/recipe';

export const PIPELINE_DRAFT_KEY = 'cnori.pipeline.draft.v1';

/** The file an export step writes, and what it was chosen for: asked again when either changes. */
export interface ExportTarget {
  path: string;
  format: string;
  inputId: string;
}

/** A result added to the scene, as it was added. */
export interface MountedResult {
  entityId: string;
  name: string;
  cloudId: number;
  version: number;
}

export interface PipelineState {
  recipe: Recipe;
  /** Scene entities chosen in the panel; null = the obvious one, if there is one. */
  inputId: string | null;
  refCloudId: string | null;
  refMeshId: string | null;
  /** A new run takes the place of the last result, unless that was changed since. */
  replaceLast: boolean;
  running: boolean;
  /** The run's job, once the files to write are chosen. */
  jobId: string | null;
  runningStepId: string | null;
  failure: { stepId: string; error: string } | null;
  exportTargets: Record<string, ExportTarget>;
  /** Export steps that wrote their file: the result they wrote (its key) and the card's text. */
  written: Record<string, { key: string; text: string }>;
  lastResult: { inputId: string; entities: MountedResult[] } | null;
  /** Changes whenever the kept results do. */
  cacheRevision: number;

  setRecipe: (recipe: Recipe) => void;
  setRecipeInfo: (info: Partial<Pick<Recipe, 'name' | 'description'>>) => void;
  addStep: (op: PipeOpId) => void;
  /** Puts a removed step back. */
  insertStep: (step: PipeStep, index: number) => void;
  removeStep: (id: string) => void;
  moveStep: (id: string, by: -1 | 1) => void;
  setStepEnabled: (id: string, enabled: boolean) => void;
  setStepParam: (id: string, param: string, value: ParamValue) => void;
  setInputs: (inputs: Partial<Pick<PipelineState, 'inputId' | 'refCloudId' | 'refMeshId'>>) => void;
  setReplaceLast: (on: boolean) => void;
}

function readDraft(): Recipe {
  try {
    const text = globalThis.localStorage?.getItem(PIPELINE_DRAFT_KEY);
    return text ? parseRecipe(text) : emptyRecipe();
  } catch {
    return emptyRecipe(); // no storage, or a draft of another version
  }
}

function writeDraft(recipe: Recipe): void {
  try {
    globalThis.localStorage?.setItem(PIPELINE_DRAFT_KEY, serializeRecipe(recipe));
  } catch {
    // Ignore storage quota/security errors: the draft just is not kept.
  }
}

export const usePipelineStore = create<PipelineState>((set, get) => {
  const edit = (change: Partial<Recipe>): void => set({ recipe: { ...get().recipe, ...change }, failure: null });
  const editSteps = (fn: (steps: PipeStep[]) => PipeStep[]): void => edit({ steps: fn([...get().recipe.steps]) });
  const editStep = (id: string, fn: (s: PipeStep) => PipeStep): void => editSteps((steps) => steps.map((s) => (s.id === id ? fn(s) : s)));

  return {
    recipe: readDraft(),
    inputId: null,
    refCloudId: null,
    refMeshId: null,
    replaceLast: true,
    running: false,
    jobId: null,
    runningStepId: null,
    failure: null,
    exportTargets: {},
    written: {},
    lastResult: null,
    cacheRevision: 0,

    setRecipe: (recipe) => set({ recipe, failure: null }),
    setRecipeInfo: (info) => set({ recipe: { ...get().recipe, ...info } }),
    addStep: (op) => editSteps((steps) => (steps.length < MAX_PIPE_STEPS ? [...steps, makeStep(op)] : steps)),
    insertStep: (step, index) =>
      editSteps((steps) => (steps.some((s) => s.id === step.id) ? steps : [...steps.slice(0, index), step, ...steps.slice(index)])),
    removeStep: (id) => editSteps((steps) => steps.filter((s) => s.id !== id)),
    moveStep: (id, by) =>
      editSteps((steps) => {
        const from = steps.findIndex((s) => s.id === id);
        const to = from + by;
        if (from >= 0 && to >= 0 && to < steps.length) [steps[from], steps[to]] = [steps[to], steps[from]];
        return steps;
      }),
    setStepEnabled: (id, enabled) => editStep(id, (s) => ({ ...s, enabled })),
    setStepParam: (id, param, value) => editStep(id, (s) => ({ ...s, params: { ...s.params, [param]: value } })),
    setInputs: (inputs) => set({ ...inputs, failure: null }),
    setReplaceLast: (replaceLast) => set({ replaceLast }),
  };
});

usePipelineStore.subscribe((s, prev) => {
  if (s.recipe !== prev.recipe) writeDraft(s.recipe);
});
