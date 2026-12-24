/** Phase 8.2: a sentence becomes steps in the Pipeline panel, on the real engine and stores. Nothing runs by itself. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import type { ChatMessage } from '@shared/assistant/settings';
import { makeStep } from '@shared/pipeline/recipe';
import {
  applyFixAction,
  askServerAction,
  buildFromTextAction,
  cloudFacts,
  isMeasured,
  measureInputsAction,
  pipelineAdvice,
  requestScene,
  saveServerSettings,
} from '@ui/actions/assistantActions';
import { resolvePipelineInputs } from '@ui/actions/pipelineActions';
import { filterPaletteActions, withRecipeEntry, type PaletteAction } from '@ui/components/CommandPalette';
import { useAssistantStore } from '@ui/stores/assistantStore';
import { useJobStore } from '@ui/stores/jobStore';
import { usePipelineStore } from '@ui/stores/pipelineStore';
import { useSceneStore } from '@ui/stores/sceneStore';

const native = loadNativeAddon();
const scene = () => useSceneStore.getState();
const pipe = () => usePipelineStore.getState();
const helper = () => useAssistantStore.getState();
const inputs = () => resolvePipelineInputs(scene().entities, scene().selectedIds, pipe());
const steps = () => pipe().recipe.steps;

let dir = '';
let dnaCalls = 0;
let sent: ChatMessage[][] = [];
let answers: Array<string | Error> = [];
let ids: number[] = [];
let scan = '';
let ref = '';

/** A 10 cm grid of 5 x 5 m, moved along x. */
async function addCloud(name: string, dx: number): Promise<string> {
  const rows: string[] = [];
  for (let i = 0; i < 50; ++i) for (let j = 0; j < 50; ++j) rows.push(`${(i * 0.1 + dx).toFixed(3)} ${(j * 0.1).toFixed(3)} ${(0.2 * Math.sin(i * 0.2)).toFixed(4)}`);
  const file = path.join(dir, name);
  fs.writeFileSync(file, `${rows.join('\n')}\n`);
  const cloud = (await native.loadCloudAsync(file).promise).clouds[0];
  ids.push(cloud.id);
  const { meta } = await native.buildOctreeAsync(cloud.id, {}).promise;
  return scene().addPointCloudEntity({ name, cloudId: cloud.id, octreeMeta: meta, cloudSummary: cloud, recordUndo: false });
}

describe('8.2 from a sentence to the panel', () => {
  beforeEach(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-assist-'));
    [dnaCalls, sent, answers, ids] = [0, [], [], []];
    vi.stubGlobal('window', {
      cnori: {
        bindNextCall: () => {},
        computeCloudDna: (id: number) => (++dnaCalls, native.computeCloudDnaAsync(id)),
        askAssistant: async (messages: ChatMessage[]) => {
          sent.push(messages);
          const a = answers.shift() ?? new Error('no answer planned');
          if (a instanceof Error) throw a;
          return a;
        },
        setAssistantSettings: async () => {
          throw new Error("Error invoking remote method 'assistant:set': Error: Enter the name of the model.");
        },
      },
    });
    scene().resetStore();
    useJobStore.setState({ jobs: [] });
    useAssistantStore.setState({ text: '', reply: null, asking: false, measuring: false, spacing: {} });
    usePipelineStore.setState({ inputId: null, refCloudId: null, refMeshId: null, running: false, failure: null });
    pipe().setRecipe({ name: 'Mine', description: '', steps: [makeStep('merge')] });
    scan = await addCloud('Scan B.xyz', 0);
    ref = await addCloud('Scan A.xyz', 2.5);
  });
  afterEach(() => {
    scene().resetStore();
    for (const id of ids) native.removeCloud(id);
    vi.unstubAllGlobals();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('shows the steps for the named clouds, fits settings nobody gave, and can be taken back', async () => {
    const mine = pipe().recipe;
    expect(await buildFromTextAction('compute normals with radius 5 cm, geometric features, align Scan B to Scan A')).toBe(true);
    expect(steps().map((s) => s.op)).toEqual(['normals', 'features', 'icp']);
    expect(pipe()).toMatchObject({ inputId: scan, refCloudId: ref, running: false });
    // The points are 10 cm apart: 5 cm was asked for and stays, with a warning; the rest fits.
    expect(steps()[0].params.radius).toBe(0.05);
    expect(steps()[1].params.radius).toBe(0.5);
    expect(steps()[2].params.overlap).toBe(45); // 2.4 of 4.9 m
    const { spacing } = helper();
    const advice = pipelineAdvice(steps(), inputs(), spacing, {});
    expect(Object.keys(advice)).toEqual([steps()[0].id]);
    applyFixAction(steps()[0].id, advice[steps()[0].id][0].fix!.params);
    expect(pipelineAdvice(steps(), inputs(), spacing, {})).toEqual({});

    scene().logs.at(-1)!.note!.action!.onClick();
    expect(pipe()).toMatchObject({ recipe: mine, inputId: null, refCloudId: null });
  });

  it('a sentence without a name is about the selected cloud, not the one of the sentence before', async () => {
    await buildFromTextAction('clean Scan A');
    expect(inputs().input!.id).toBe(ref);
    scene().selectEntity(scan);
    await buildFromTextAction('compute roughness');
    expect(inputs().input!.id).toBe(scan);
    // A cloud picked in the panel counts until another one is selected.
    scene().selectEntity(ref);
    scene().selectEntity(scan);
    pipe().setInputs({ inputId: ref });
    await buildFromTextAction('compute normals');
    expect(inputs().input!.id).toBe(ref);
    // Naming the same cloud again is a choice too.
    scene().selectEntity(ref);
    scene().selectEntity(scan);
    await buildFromTextAction('clean Scan A');
    await buildFromTextAction('compute normals');
    expect(inputs().input!.id).toBe(ref);
    // The reference of before is not compared with itself.
    pipe().setInputs({ inputId: ref, refCloudId: scan });
    scene().selectEntity(ref);
    scene().selectEntity(scan);
    await buildFromTextAction('compare the clouds');
    expect(inputs()).toMatchObject({ input: { id: scan }, refCloud: { id: ref } });
  });

  it('a new recipe leaves the last result in the scene, and is named after what it does', async () => {
    usePipelineStore.setState({ lastResult: { inputId: scan, entities: [] } });
    await buildFromTextAction('clean Scan B and compute normals');
    expect(pipe().lastResult).toBeNull();
    expect(pipe().recipe.name).toBe('Remove noise, Compute normals');
    await buildFromTextAction('remove the trees');
    expect(helper().reply!.notes).toHaveLength(1);
  });

  it('measures each cloud once, and only the chosen ones', async () => {
    pipe().setInputs({ inputId: scan, refCloudId: ref });
    expect(isMeasured(inputs(), helper().spacing)).toBe(false);
    expect(await measureInputsAction()).toBe(true);
    expect(await measureInputsAction()).toBe(true);
    expect(dnaCalls).toBe(2);
    expect(isMeasured(inputs(), helper().spacing)).toBe(true);
    expect(cloudFacts(inputs().input!, helper().spacing).spacing).toBeCloseTo(0.1, 2);
  });

  it('facts follow the place and size the scene shows a cloud in', () => {
    const e = resolvePipelineInputs(scene().entities, [scan], pipe()).input!;
    const key = `${e.cloudId}@${e.cloudSummary.version}`;
    const moved = { ...e, transform: [0, -2, 0, 100, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1] };
    const f = cloudFacts(moved, { [key]: 0.1 });
    expect(f.spacing).toBeCloseTo(0.2);
    expect(f.bounds[0]).toBeCloseTo(100 - 9.8, 3);
    expect(f.bounds[3]).toBeCloseTo(100, 3);
    expect(f.bounds[4]).toBeCloseTo(9.8, 3);
  });

  it('text without a step leaves the recipe alone and says so', async () => {
    const mine = pipe().recipe;
    expect(await buildFromTextAction('make it nice')).toBe(false);
    expect(pipe().recipe).toBe(mine);
    expect(helper().reply).toMatchObject({ failed: true, notUnderstood: ['make it nice'] });
    expect(sent).toEqual([]); // the server is never asked without a click
  });

  it('an edit made while the clouds are measured is kept', async () => {
    const done = buildFromTextAction('align Scan B to Scan A');
    pipe().setStepParam(steps()[0].id, 'overlap', 95); // measured, it would become 45
    await done;
    expect(steps()[0].params.overlap).toBe(95);
  });

  it('asks the AI server with labels only, and shows its steps with its own settings', async () => {
    answers = [JSON.stringify({ name: 'Fit', input: 'c1', reference: 'c2', steps: [{ op: 'normals', params: { radius: 0.05 } }, { op: 'icp' }], note: 'Aligned.' })];
    expect(await askServerAction('put Scan B on Scan A.xyz')).toBe(true);
    expect(sent[0][1].content).toContain('put c1 on c2');
    expect(sent[0][1].content).not.toMatch(/Scan|xyz/);
    expect(steps().map((s) => s.op)).toEqual(['normals', 'icp']);
    expect(steps()[0].params.radius).toBe(0.05);
    expect(pipe()).toMatchObject({ inputId: scan, refCloudId: ref, running: false, recipe: { name: 'Fit' } });
    expect(helper()).toMatchObject({ asking: false, reply: { note: 'Aligned.', failed: false } });
  });

  it('a wrong answer is corrected once; a second one changes nothing', async () => {
    const bad = JSON.stringify({ steps: [{ op: 'explode' }] });
    answers = [bad, JSON.stringify({ steps: [{ op: 'noise' }] })];
    expect(await askServerAction('clean it')).toBe(true);
    expect(sent[1].at(-1)!.content).toContain('refused');
    const mine = pipe().recipe;
    answers = [bad, bad];
    expect(await askServerAction('clean it')).toBe(false);
    expect(pipe().recipe).toBe(mine);
    expect(helper().reply!.note).toContain('not a valid recipe');
  });

  it('server errors are shown without Electron’s wrapping; Cancel shows nothing', async () => {
    answers = [new Error("Error invoking remote method 'assistant:ask': Error: The AI server refused the key. Check it in Settings.")];
    expect(await askServerAction('x y')).toBe(false);
    expect(helper().reply!.note).toBe('The AI server refused the key. Check it in Settings.');
    answers = [new Error("Error invoking remote method 'assistant:ask': Error: Cancelled")];
    expect(await askServerAction('x y')).toBe(false);
    expect(helper()).toMatchObject({ reply: null, asking: false });
    expect(await saveServerSettings({ enabled: true, baseUrl: 'http://localhost', model: '' })).toBe('Enter the name of the model.');
  });

  it('an answer for a cloud that was removed meanwhile is not used', async () => {
    const mine = pipe().recipe;
    answers = [JSON.stringify({ input: 'c1', steps: [{ op: 'noise' }] })];
    const done = askServerAction('clean Scan B');
    scene().removeEntities([scan]);
    expect(await done).toBe(false);
    expect(pipe().recipe).toBe(mine);
  });

  it('Ctrl+K offers a recipe for a sentence, without hiding commands', () => {
    const sor: PaletteAction = { id: 'sor', category: 'Filter', label: 'Remove noise (SOR)', run: () => {} };
    const s = requestScene(scene().entities);
    const find = (q: string) => withRecipeEntry(filterPaletteActions([sor], q), q, s).map((a) => a.label);
    expect(find('remove noise')).toEqual(['Remove noise (SOR)', 'Build Steps: Remove noise']);
    expect(find('clean noise then align Scan B to Scan A')).toEqual(['Build Steps: Remove noise → Align to reference (ICP)']);
    expect(find('noise')).toEqual(['Remove noise (SOR)']);
    expect(find('jump to ref')).toEqual([]);
  });
});
