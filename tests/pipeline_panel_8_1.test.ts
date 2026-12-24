/** Phase 8.1 steps 4 and 5: editing the recipe, recipe files and the ready-made recipes. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { PIPE_OPS, makeStep, parseRecipe, serializeRecipe, stepProblem } from '@shared/pipeline/recipe';
import { RECIPE_PRESETS, presetRecipe } from '@shared/pipeline/presets';
import { openPipelineAction, planPipeline, removeStepAction, loadRecipeAction, savePipelineAction } from '@ui/actions/pipelineActions';
import { explainError } from '@ui/feedback';
import { usePipelineStore } from '@ui/stores/pipelineStore';
import { useSceneStore } from '@ui/stores/sceneStore';

const pipe = () => usePipelineStore.getState();
const ops = () => pipe().recipe.steps.map((s) => s.op);
const lastLog = () => useSceneStore.getState().logs.at(-1)!;

describe('8.1 recipe in the panel', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
    usePipelineStore.setState({ running: false, failure: null });
    pipe().setRecipe({ name: 'New recipe', description: '', steps: [makeStep('noise'), makeStep('icp'), makeStep('c2c')] });
  });

  it('ready-made recipes are valid, runnable once inputs are chosen, and survive a file', () => {
    expect(new Set(RECIPE_PRESETS.map((p) => p.name)).size).toBe(RECIPE_PRESETS.length);
    for (const p of RECIPE_PRESETS) {
      const recipe = presetRecipe(p);
      for (const s of recipe.steps) expect(stepProblem(s, { cloud: true, mesh: true })).toBeNull();
      expect(parseRecipe(serializeRecipe(recipe)).steps.map((s) => s.params)).toEqual(recipe.steps.map((s) => s.params));
    }
  });

  it('moves, switches off, edits and adds steps without touching the others', () => {
    const [noise, icp, c2c] = pipe().recipe.steps;
    pipe().moveStep(c2c.id, -1);
    expect(ops()).toEqual(['noise', 'c2c', 'icp']);
    pipe().moveStep(noise.id, -1);
    pipe().moveStep(icp.id, 1);
    expect(ops()).toEqual(['noise', 'c2c', 'icp']);
    pipe().setStepEnabled(icp.id, false);
    pipe().setStepParam(noise.id, 'k', 20);
    pipe().addStep('export');
    expect(ops()).toEqual(['noise', 'c2c', 'icp', 'export']);
    expect(pipe().recipe.steps.map((s) => s.enabled)).toEqual([true, true, false, true]);
    expect(pipe().recipe.steps[0].params.k).toBe(20);
    expect(noise.params.k).toBe(6); // the old recipe object is a snapshot others may hold
  });

  it('a removed step comes back in its place with its settings, whatever was edited since', () => {
    const icp = pipe().recipe.steps[1];
    pipe().setStepParam(icp.id, 'overlap', 60);
    removeStepAction(icp.id);
    expect(ops()).toEqual(['noise', 'c2c']);
    expect(lastLog().note).toMatchObject({ title: 'Removed step 2: Align to reference (ICP)', action: { label: 'Undo' } });
    pipe().setStepParam(pipe().recipe.steps[0].id, 'k', 9);
    lastLog().note!.action!.onClick();
    lastLog().note!.action!.onClick(); // a second click changes nothing
    expect(ops()).toEqual(['noise', 'icp', 'c2c']);
    expect(pipe().recipe.steps[1].params.overlap).toBe(60);
    expect(pipe().recipe.steps[0].params.k).toBe(9);
  });

  it('loading another recipe can be taken back', () => {
    const mine = pipe().recipe;
    loadRecipeAction(presetRecipe(RECIPE_PRESETS[0]), 'Loaded');
    expect(pipe().recipe.name).toBe('Clean a scan');
    lastLog().note!.action!.onClick();
    expect(pipe().recipe).toBe(mine);
  });

  it('saves and opens files; an unnamed recipe takes the name of its file', async () => {
    let saved = '';
    vi.stubGlobal('window', {
      cnori: {
        savePipelineFile: async (_n: string, text: string) => ((saved = text), 'C:\\work\\My survey.cnori-pipe'),
        openPipelineFile: async () => ({ filePath: 'C:\\work\\Renamed.cnori-pipe', text: saved }),
      },
    });
    await savePipelineAction();
    expect(pipe().recipe.name).toBe('My survey');
    expect(lastLog().note!.title).toBe('Saved My survey.cnori-pipe');
    pipe().setRecipe({ name: 'x', description: '', steps: [] });
    await openPipelineAction();
    expect(pipe().recipe.name).toBe('Renamed');
    expect(ops()).toEqual(['noise', 'icp', 'c2c']);
    vi.unstubAllGlobals();
  });

  it('a file that cannot be used changes nothing and says why in the notification', async () => {
    const mine = pipe().recipe;
    const open = async (text: string | null) => {
      vi.stubGlobal('window', { cnori: { openPipelineFile: async () => ({ filePath: 'C:\\a.cnori-pipe', text }) } });
      await openPipelineAction();
      expect(pipe().recipe).toBe(mine);
      const reason = /^Opening the recipe failed: ([\s\S]+)$/.exec(lastLog().message)![1];
      // The plain-words table must not swap our explanation for a general one.
      expect(explainError(reason).text).toBe(reason);
      return reason;
    };
    expect(await open(null)).toMatch(/too large/);
    expect(await open('{')).toMatch(/damaged/);
    expect(await open('{"format":"cnori-pipe","version":9}')).toMatch(/newer version/);
    expect(await open('{"format":"cnori-pipe","version":1,"name":"","steps":[{"op":"noise","params":{"k":0}}]}')).toMatch(/^Step 1 \(Remove noise\)/);
    vi.unstubAllGlobals();
  });

  it('every card says something for every operation before anything ran', () => {
    pipe().setRecipe({ name: 'x', description: '', steps: PIPE_OPS.map((o) => makeStep(o.id)) });
    const plan = planPipeline(pipe(), { input: null, refCloud: null, refMesh: null });
    const states = Object.fromEntries(pipe().recipe.steps.map((s) => [s.op, plan[s.id]]));
    expect(states.noise).toEqual({ state: 'waiting' });
    expect(states.icp).toEqual({ state: 'problem', text: 'Choose a reference cloud' });
    expect(states.c2m).toEqual({ state: 'problem', text: 'Choose a reference mesh' });
  });
});
