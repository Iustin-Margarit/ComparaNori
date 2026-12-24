/** Phase 8.2 UX: people find out that steps can be described in words, and the ICP tool checks its result (BL-133). */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { compileRequest, type RequestScene } from '@shared/assistant/compile';
import { exampleRequests } from '@shared/assistant/examples';
import { ASSISTANT_SERVERS, checkBaseUrl, whoSees } from '@shared/assistant/settings';
import type { IcpResult } from '@shared/ipc';
import { installDescribeTip, openDescribeAction } from '@ui/actions/assistantActions';
import { runIcpAction } from '@ui/actions/compareActions';
import { PipelinePanel } from '@ui/components/PipelinePanel';
import { startTutorial, useTutorialStore } from '@ui/stores/tutorialStore';
import { useJobStore } from '@ui/stores/jobStore';
import { installNativeResourceGc } from '@ui/stores/nativeResources';
import { useSceneStore } from '@ui/stores/sceneStore';
import { parseStoredUiPrefs, useUiPrefsStore } from '@ui/stores/uiPrefsStore';

const native = loadNativeAddon();
const scene = () => useSceneStore.getState();
const lastLog = () => scene().logs.at(-1)!;
const flush = async () => {
  for (let i = 0; i < 6; ++i) await new Promise((r) => setTimeout(r, 0));
};

describe('8.2 UX: example sentences', () => {
  const clouds = (...names: string[]): RequestScene => ({ clouds: names.map((name, i) => ({ id: `c${i}`, name, points: 1000 })), meshes: [] });

  it('every example is understood completely, whatever is open', () => {
    for (const s of [clouds(), clouds('sw1'), clouds('sw1', 'sw2'), clouds('Scan A.laz', '2026-12-17 roof', 'x'), clouds('noise', 'ground')]) {
      const list = exampleRequests(s);
      expect(list.length).toBeGreaterThan(0);
      for (const t of list) {
        const r = compileRequest(t, s);
        expect(r.steps.length).toBeGreaterThan(0);
        expect(r.notUnderstood).toEqual([]);
      }
    }
  });

  it('uses the names of two open clouds, but never compares a result with its own cloud', () => {
    expect(exampleRequests(clouds('sw1', 'sw2'))[0]).toBe('align sw2 to sw1 and compare them');
    expect(exampleRequests(clouds('sw1', 'sw1 - Remove noise')).join()).not.toMatch(/align|between/);
    expect(exampleRequests(clouds('sw1', 'sw1 - Remove noise', 'sw2'))[0]).toBe('align sw2 to sw1 and compare them');
    expect(exampleRequests(clouds('a'.repeat(60), 'b'.repeat(60))).join()).not.toMatch(/align/);
  });
});

describe('8.2 UX: the AI page', () => {
  it('fills in addresses that are safe for a key, and says who sees the text', () => {
    for (const s of ASSISTANT_SERVERS) {
      const c = checkBaseUrl(s.baseUrl);
      expect(c.url).toBe(s.baseUrl); // the button stays lit after saving
      expect(c.secure).toBe(true);
      expect(c.local).toBe(!s.needsKey);
    }
    expect(whoSees('http://localhost:11434/v1')).toContain('on your computer');
    expect(whoSees('https://api.openai.com/v1')).toContain('sent to api.openai.com');
    expect(whoSees('http://192.168.1.20:1234/v1')).toContain('sent to 192.168.1.20');
    expect(whoSees('')).toBe('');
  });
});

describe('8.2 UX: the panel for someone who starts', () => {
  it('says what to do and offers sentences, the AI and ready-made recipes, and nothing that needs steps', () => {
    const html = renderToStaticMarkup(createElement(PipelinePanel));
    for (const text of ['Say What You Want', 'in English or Romanian', 'clean the noise and keep only the ground', 'Set Up AI…', 'Ready-Made Recipe', 'Add Step']) {
      expect(html).toContain(text);
    }
    for (const text of ['Run Recipe', 'Replace the last result', 'Run on', 'Check Settings']) expect(html).not.toContain(text);
  });
});

describe('8.2 UX: opening the box', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('takes the cursor after a closing menu gave it back, and waits for a panel that is still mounting', () => {
    const frames: Array<() => void> = [];
    const field = { focus: vi.fn() };
    let mounted = true;
    vi.stubGlobal('requestAnimationFrame', (f: () => void) => frames.push(f));
    vi.stubGlobal('document', { getElementById: (id: string) => (mounted && id === 'pipe-describe' ? field : null) });
    openDescribeAction();
    expect(field.focus).not.toHaveBeenCalled();
    frames.shift()!();
    expect(field.focus).toHaveBeenCalledTimes(1);
    mounted = false;
    openDescribeAction();
    frames.shift()!();
    mounted = true;
    frames.shift()!();
    expect(field.focus).toHaveBeenCalledTimes(2);
    expect(frames).toEqual([]);
  });
});

describe('8.2 UX with the engine', () => {
  let dir = '';
  let off: Array<() => void> = [];
  let start = 0;
  let icp: Partial<IcpResult> = {};

  async function addCloud(name: string, dx: number): Promise<string> {
    const rows: string[] = [];
    for (let i = 0; i < 60; ++i) for (let j = 0; j < 60; ++j) rows.push(`${i * 0.05 + dx} ${j * 0.05} ${(0.3 * Math.sin(i * 0.2)).toFixed(4)}`);
    const file = path.join(dir, `${name}.xyz`);
    fs.writeFileSync(file, `${rows.join('\n')}\n`);
    const cloud = (await native.loadCloudAsync(file).promise).clouds[0];
    const { meta } = await native.buildOctreeAsync(cloud.id, {}).promise;
    return scene().addPointCloudEntity({ name, cloudId: cloud.id, octreeMeta: meta, cloudSummary: cloud, recordUndo: false });
  }

  beforeEach(() => {
    start = native.listClouds().length;
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-ux-'));
    icp = { finalRms: 0.004, iterations: 8, matchedCount: 3600, elapsedMs: 5, rmsHistory: [0.01, 0.004] };
    vi.stubGlobal('window', {
      cnori: {
        bindNextCall: () => {},
        cancelJob: async () => true,
        // The engine's error is faked; the cloud really moves (1 mm), so there is a step to undo.
        runIcp: async (_ref: number, id: number) => ({
          ...icp,
          cloud: await native.applyTransformToCloud(id, [1, 0, 0, 0.001, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], true),
        }),
        buildOctree: (id: number, o: object) => native.buildOctreeAsync(id, o).promise,
        computeCloudDna: (id: number) => native.computeCloudDnaAsync(id),
        subsampleCloud: (id: number, p: never) => native.subsampleCloudAsync(id, p),
        computeC2CDistance: (r: number, c: number, p: never, rs: never, cs: never) => native.computeC2CDistanceAsync(r, c, p, rs, cs),
        computeScalarHistogram: async (id: number, f: string, b: number) => native.computeScalarHistogram(id, f, b),
      },
    });
    scene().resetStore();
    useJobStore.setState({ jobs: [] });
    useUiPrefsStore.setState({ describeTipSeen: false });
    useTutorialStore.setState({ step: null, tip: false });
    off = [
      installNativeResourceGc({
        removeCloud: (id) => native.removeCloud(id),
        removeOctree: (id) => native.removeOctree(id),
        removeMesh: (id) => native.removeMesh(id),
        releaseCloudVersions: (id, v) => native.releaseCloudVersions(id, v),
        onEngineEvent: () => () => {},
      }),
    ];
  });
  afterEach(async () => {
    vi.useRealTimers();
    scene().resetStore();
    await flush();
    expect(native.listClouds().length).toBe(start); // the check leaves nothing behind
    for (const f of off) f();
    vi.unstubAllGlobals();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const params = { mode: 'pointToPlane' as const };

  it('ICP: the same small error is praised when the surfaces meet, and doubted when they do not', async () => {
    const [a, b, far] = [await addCloud('a', 0), await addCloud('b', 0.01), await addCloud('far', 40)];
    const good = await runIcpAction(a, b, params);
    expect(good!.fit!.onSurface).toBeGreaterThan(0.9);
    expect(lastLog()).toMatchObject({ level: 'ok', note: { title: 'Aligned b onto a', message: 'RMS error 4.00 mm after 8 steps' } });
    const bad = await runIcpAction(a, far, params);
    expect(bad!.fit!.near).toBe(0);
    expect(lastLog()).toMatchObject({ level: 'warn', note: { title: 'Aligned far onto a, but probably wrong', action: { label: 'Undo' } } });
    expect(useJobStore.getState().jobs.map((j) => j.status)).toEqual(['done', 'done']);
    await flush();
    expect(native.listClouds().length).toBe(start + 3);
  });

  it('ICP: works from where the clouds are shown, and checks them there', async () => {
    const [a, b] = [await addCloud('a', 0), await addCloud('b', 0)];
    const moved = [1, 0, 0, 7, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    scene().setEntityTransformRaw(a, moved);
    const runIcp = vi.spyOn(window.cnori, 'runIcp');
    const res = await runIcpAction(a, b, params);
    expect(runIcp.mock.calls[0].slice(3)).toEqual([true, moved, null]);
    expect(res!.fit!.near).toBe(0); // the reference is shown 7 m away
  });

  it('ICP: refuses one cloud as both, and ends its job when the engine fails', async () => {
    const [a, b] = [await addCloud('a', 0), await addCloud('b', 0)];
    expect(await runIcpAction(a, a, params)).toBeNull();
    expect(lastLog().level).toBe('warn');
    window.cnori.runIcp = async () => {
      throw new Error('too few points');
    };
    expect(await runIcpAction(a, b, params)).toBeNull();
    expect(useJobStore.getState().jobs.map((j) => j.status)).toEqual(['error']);
  });

  it('the tip points at the Pipeline once, after the first cloud, and leaves when it is found', async () => {
    const tip = () => useTutorialStore.getState().tip;
    off.push(installDescribeTip(() => true));
    await addCloud('a', 0);
    expect(tip()).toBe(false); // first a look at the cloud
    await new Promise((r) => setTimeout(r, 1700));
    expect(tip()).toBe(true);
    openDescribeAction();
    expect(tip()).toBe(false);
    await addCloud('b', 1);
    await new Promise((r) => setTimeout(r, 1700));
    expect(tip()).toBe(false);
    expect(parseStoredUiPrefs(JSON.stringify({ describeTipSeen: true })).describeTipSeen).toBe(true);
  });

  it('no tip in a smoke test, during the tutorial, or once the panel was found', async () => {
    let live = false;
    off.push(installDescribeTip(() => live));
    await addCloud('a', 0);
    await new Promise((r) => setTimeout(r, 1700));
    expect(useTutorialStore.getState().tip).toBe(false);
    live = true;
    startTutorial();
    await addCloud('b', 0);
    await new Promise((r) => setTimeout(r, 1700));
    expect(useTutorialStore.getState().tip).toBe(false);
    useTutorialStore.setState({ step: null });
    openDescribeAction();
    await addCloud('c', 0);
    await new Promise((r) => setTimeout(r, 1700));
    expect(useTutorialStore.getState().tip).toBe(false);
  });
});
