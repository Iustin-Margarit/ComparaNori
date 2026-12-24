/** Phase 8.7: editing the views, the preview, the export loop, and what a project keeps. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CadCamera } from '@engine/camera/cadCamera';
import { eyeOf } from '@engine/film/cameraPath';
import type { FilmFrameOptions, ViewportEngine } from '@engine/viewportEngine';
import type { OctreeMeta } from '@shared/ipc';
import {
  addViewAction,
  clearFlythrough,
  exportFlythroughAction,
  filmStage,
  goToViewAction,
  looksTheSame,
  moveViewAction,
  playPreviewAction,
  removeViewAction,
  replaceViewAction,
  seekPreviewAction,
  setGapAction,
  setTripSecondsAction,
  stopPreviewAction,
  turnAroundAction,
} from '@ui/actions/flythroughActions';
import { flythroughFromManifest, flythroughToManifest } from '@ui/actions/projectManifest';
import { newSceneAction, trackAnnotationEdits } from '@ui/actions/projectActions';
import { registerViewportEngine, shownColorBar } from '@ui/actions/workspaceActions';
import { colorModePatch } from '@ui/components/colorRange';
import { filmFrameRect, tripShape } from '@ui/components/viewport/flythroughOverlay';
import { toastForLog } from '@ui/feedback';
import { handleAppKeyDown } from '@ui/shortcuts';
import {
  cameraInFrame,
  filmFrameCount,
  flythroughBlockReason,
  flythroughPath,
  useFlythroughStore,
} from '@ui/stores/flythroughStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useSceneStore } from '@ui/stores/sceneStore';

const fly = () => useFlythroughStore.getState();
const scene = () => useSceneStore.getState();
const lastLog = () => scene().logs.at(-1)!;
const yaws = () => fly().views.map((v) => v.camera.yaw);
const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 9, valid: true };

let camera: CadCamera;
let shots: Array<{ yaw: number; opts: FilmFrameOptions }>;
let filming: boolean[];
let onShot: (n: number) => void;
let complete: (n: number) => boolean;
let calls: string[];
let writes: number[];
let failWrite: string | null;
let frames: Array<(t: number) => void>;

/** The next animation frames of the preview, `ms` apart. */
let clock = 0;
const tick = (ms: number): void => {
  clock += ms;
  for (const f of frames.splice(0)) f(clock);
};
const settle = async () => {
  for (let i = 0; i < 6; ++i) await new Promise((r) => setTimeout(r, 0));
};
const addAt = (yaw: number): string => {
  camera.yaw = yaw;
  addViewAction();
  return fly().views.at(-1)!.id;
};
const addCloud = (rgb = false): string =>
  scene().addPointCloudEntity({
    name: 'scan.e57',
    cloudId: 1,
    octreeMeta: { octreeId: 1, totalPoints: 1, localBounds: bounds, scalarMin: 0, scalarMax: 5, scalarName: 'Intensity', hasRgb: rgb, hasIntensity: true, globalShift: [1000, 0, 0], nodes: [] } as unknown as OctreeMeta,
  });

beforeEach(() => {
  scene().resetStore();
  useHistoryStore.getState().clear();
  useJobStore.setState({ jobs: [] });
  useFlythroughStore.setState({ ...fly(), exporting: false, jobId: null, options: { format: 'png', height: 720, fps: 30, showTriad: false, showColorBar: false } });
  fly().reset();
  camera = new CadCamera();
  shots = [];
  filming = [];
  calls = [];
  writes = [];
  frames = [];
  failWrite = null;
  onShot = () => {};
  complete = () => true;
  registerViewportEngine({
    camera,
    setFilming: (on: boolean) => filming.push(on),
    renderFrameNow: () => true,
    renderFilmFrame: async (opts: FilmFrameOptions) => {
      shots.push({ yaw: opts.camera.yaw, opts });
      onShot(shots.length);
      const canvas = { toDataURL: () => 'data:image/jpeg;base64,AAAA', toBlob: (cb: (b: Blob) => void) => cb(new Blob(['png'])) };
      return { canvas, complete: complete(shots.length) };
    },
  } as unknown as ViewportEngine);
  vi.stubGlobal('requestAnimationFrame', (f: (t: number) => void) => frames.push(f));
  vi.stubGlobal('cancelAnimationFrame', () => frames.splice(0));
  vi.stubGlobal('window', {
    cnori: {
      setDirtyState: async () => {},
      beginFilmExport: async (format: string, name: string) => (calls.push(`begin ${format} ${name}`), 'tok'),
      writeFilm: async (_t: string, at: number) => {
        if (failWrite) throw new Error(failWrite);
        writes.push(at);
      },
      commitFilm: async () => (calls.push('commit'), 'C:\\out\\scan flythrough'),
      abortFilm: async () => void calls.push('abort'),
    },
  });
  addCloud();
});

afterEach(async () => {
  await settle();
  registerViewportEngine(null);
  vi.unstubAllGlobals();
  fly().reset();
  scene().resetStore();
});

describe('8.7 views', () => {
  it('adds what the 3D view shows, with a picture of its own', async () => {
    addAt(1);
    addAt(2);
    expect(yaws()).toEqual([1, 2]);
    expect(fly().gaps).toEqual([3]);
    await settle();
    expect(fly().views.map((v) => fly().pictures[v.picture])).toEqual(['data:image/jpeg;base64,AAAA', 'data:image/jpeg;base64,AAAA']);
    expect(shots.map((s) => s.yaw)).toEqual([1, 2]);
  });

  it('every edit is one step back and forward', () => {
    const [a, b, c] = [addAt(1), addAt(2), addAt(3)];
    setGapAction(0, 5);
    moveViewAction(c, -1);
    camera.yaw = 9;
    replaceViewAction(b);
    removeViewAction(a);
    expect(yaws()).toEqual([3, 9]);
    const undo = () => useHistoryStore.getState().undo();
    undo();
    expect(yaws()).toEqual([1, 3, 9]);
    expect(fly().gaps).toEqual([5, 3]);
    undo();
    expect(yaws()).toEqual([1, 3, 2]);
    undo();
    expect(yaws()).toEqual([1, 2, 3]);
    undo();
    expect(fly().gaps).toEqual([3, 3]);
    useHistoryStore.getState().redo();
    expect(fly().gaps).toEqual([5, 3]);
  });

  it('removing a view offers it back; the edges cannot be moved out', () => {
    const [a, b] = [addAt(1), addAt(2)];
    moveViewAction(a, -1);
    moveViewAction(b, 1);
    expect(yaws()).toEqual([1, 2]);
    removeViewAction(b);
    expect(fly().gaps).toEqual([]);
    lastLog().note!.action!.onClick();
    expect(yaws()).toEqual([1, 2]);
  });

  it('turn around replaces the views in one step that can be undone', () => {
    addAt(1);
    turnAroundAction();
    expect(fly().views).toHaveLength(5);
    expect(fly().gaps).toEqual([4, 4, 4, 4]);
    expect(fly().gentle).toBe(false);
    lastLog().note!.action!.onClick();
    expect(yaws()).toEqual([1]);
    expect(fly().gentle).toBe(true);
  });

  it('the length scales every part; wrong numbers change nothing', () => {
    addAt(1);
    addAt(2);
    addAt(3);
    setGapAction(1, 6);
    setTripSecondsAction(18);
    expect(fly().gaps).toEqual([6, 12]);
    setTripSecondsAction(NaN);
    setTripSecondsAction(-1);
    expect(fly().gaps).toEqual([6, 12]);
    setGapAction(0, 100000);
    expect(fly().gaps[0]).toBe(120);
  });

  it('explains why nothing can be exported yet', () => {
    const s = { views: [] as ReturnType<typeof fly>['views'], gaps: [], options: fly().options };
    expect(flythroughBlockReason(s, true)).toContain('Open a file');
    expect(flythroughBlockReason(s, false)).toContain('two views');
    addAt(1);
    expect(flythroughBlockReason(fly(), false)).toContain('one more view');
    addAt(2);
    expect(flythroughBlockReason(fly(), false)).toBe('');
    const v = fly().views[0];
    expect(flythroughBlockReason({ views: Array(20).fill(v), gaps: Array(19).fill(120), options: fly().options }, false)).toContain('20 minutes');
    expect(filmFrameCount(9, 30)).toBe(270);
  });

  it('a view stays on the same ground when the scene origin changes', () => {
    camera.target = [7, 8, 9];
    addViewAction();
    const v = fly().views[0];
    expect(v.origin).toEqual([1000, 0, 0]);
    expect(cameraInFrame(v, [900, 10, 0]).target).toEqual([107, -2, 9]);
    expect(cameraInFrame({ ...v, origin: null }, [1, 1, 1]).target).toEqual([6, 7, 8]);
  });

  it('with no file open it says so and adds nothing', () => {
    scene().resetStore();
    addViewAction();
    turnAroundAction();
    expect(fly().views).toEqual([]);
    expect(lastLog().note?.message).toContain('Open a file first');
  });
});

describe('8.7 preview', () => {
  beforeEach(() => {
    addAt(0);
    addAt(1);
  });

  it('plays to the end by the clock, then starts over', () => {
    playPreviewAction();
    tick(0);
    tick(1500);
    expect(fly().position).toBeCloseTo(1.5, 6);
    expect(camera.yaw).toBeCloseTo(0.5, 6);
    tick(5000);
    expect(fly().playing).toBe(false);
    expect(camera.yaw).toBeCloseTo(1, 9);
    playPreviewAction();
    expect(fly().position).toBe(0);
  });

  it('gives the camera back to whoever moves it', () => {
    playPreviewAction();
    tick(0);
    tick(500);
    camera.orbit(40, 0);
    const mine = camera.yaw;
    tick(16);
    expect(fly().playing).toBe(false);
    expect(camera.yaw).toBe(mine);
  });

  it('stops with Esc, with an edit, and when the scene goes away', () => {
    const key = { key: 'Escape', ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, preventDefault: () => {} };
    playPreviewAction();
    expect(handleAppKeyDown(key)).toBe(true);
    expect(fly().playing).toBe(false);
    playPreviewAction();
    addAt(4);
    expect(fly().playing).toBe(false);
    playPreviewAction();
    tick(0);
    useHistoryStore.getState().undo();
    tick(16);
    expect(fly().playing).toBe(false);
    playPreviewAction();
    newSceneAction({ skipConfirm: true });
    expect(fly().playing).toBe(false);
    expect(fly().views).toEqual([]);
  });

  it('goes to a view or a time, with that view’s projection', () => {
    camera.projection = 'orthographic';
    const id = addAt(5);
    camera.projection = 'perspective';
    goToViewAction(id);
    expect([camera.yaw, camera.projection, scene().projection, fly().position]).toEqual([5, 'orthographic', 'orthographic', 6]);
    seekPreviewAction(-3);
    expect([camera.yaw, camera.projection]).toEqual([0, 'perspective']);
    stopPreviewAction();
  });
});

describe('8.7 export', () => {
  beforeEach(async () => {
    addAt(0);
    addAt(1);
    setGapAction(0, 0.5);
    await settle();
    shots = [];
    camera.yaw = 42;
  });

  it('draws every frame along the path, writes them in order and puts the camera back', async () => {
    expect(await exportFlythroughAction()).toBe(true);
    expect(calls).toEqual(['begin png scan flythrough', 'commit']);
    expect(writes).toEqual(Array.from({ length: 15 }, (_, i) => i + 1));
    const path = flythroughPath(fly(), scene().sceneOrigin)!;
    shots.forEach((s, i) => expect(s.yaw).toBeCloseTo(path.at(i / 30).yaw, 9));
    expect(shots[0].opts).toMatchObject({ width: 1280, height: 720 });
    expect(filming).toEqual([true, false]);
    expect(camera.yaw).toBe(42);
    expect(fly()).toMatchObject({ exporting: false, jobId: null });
    expect(lastLog().level).toBe('ok');
    expect(lastLog().note).toMatchObject({ title: 'Saved 15 images', action: { label: 'Show in Folder' } });
    expect(useJobStore.getState().jobs[0].status).toBe('done');
  });

  it('cancel stops at the next frame and leaves no file', async () => {
    onShot = (n) => n === 4 && useJobStore.getState().cancelJob(fly().jobId!);
    expect(await exportFlythroughAction()).toBe(false);
    expect(shots).toHaveLength(4);
    expect(shots[3].opts.stopped!()).toBe(true);
    expect(calls).toEqual(['begin png scan flythrough', 'abort']);
    expect(filming).toEqual([true, false]);
    expect(camera.yaw).toBe(42);
    expect(useJobStore.getState().jobs[0].status).toBe('cancelled');
    expect(lastLog()).toMatchObject({ level: 'info', message: 'Video export was cancelled' });
  });

  it('a full disk removes the file, says so and offers to try again', async () => {
    failWrite = "ENOSPC: no space left on device, write";
    expect(await exportFlythroughAction()).toBe(false);
    expect(calls.at(-1)).toBe('abort');
    expect(lastLog().level).toBe('error');
    expect(lastLog().note?.action?.label).toBe('Try Again');
    expect(fly().exporting).toBe(false);
  });

  it('says in plain words that the name is used up', async () => {
    (window.cnori as unknown as Record<string, unknown>).commitFilm = async () => {
      throw new Error("Error invoking remote method 'cnori:commit-film': Error: too many videos of this name in the folder");
    };
    expect(await exportFlythroughAction()).toBe(false);
    expect(calls.at(-1)).toBe('abort');
    const shown = toastForLog(lastLog())!;
    expect(shown.title).toBe('Video export failed');
    expect(shown.message).toBe('This folder already has too many videos of this name. Choose another name or folder.');
  });

  it('closing the save window changes nothing', async () => {
    (window.cnori as unknown as Record<string, unknown>).beginFilmExport = async () => null;
    expect(await exportFlythroughAction()).toBe(false);
    expect(useJobStore.getState().jobs).toHaveLength(0);
    expect(filming.includes(true)).toBe(false);
    expect(fly().exporting).toBe(false);
  });

  it('says how many frames lack detail, and that the scene was changed', async () => {
    complete = (n) => n % 5 !== 0;
    onShot = (n) => n === 3 && scene().setEntityTransformRaw(Object.keys(scene().entities)[0], [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(await exportFlythroughAction()).toBe(true);
    expect(lastLog().level).toBe('warn');
    expect(lastLog().note?.message).toContain('3 of 15 frames');
    expect(lastLog().note?.message).toContain('scene was changed');
  });

  it('a new scene ends it without taking the new camera', async () => {
    onShot = (n) => {
      if (n !== 3) return;
      newSceneAction({ skipConfirm: true });
      camera.yaw = -7;
    };
    expect(await exportFlythroughAction()).toBe(false);
    expect(camera.yaw).toBe(-7);
    expect(calls.at(-1)).toBe('abort');
  });

  /** Another scene is opened while the export waits for `call`. */
  const newSceneDuring = (call: 'beginFilmExport' | 'writeFilm' | 'abortFilm'): void => {
    const api = window.cnori as unknown as Record<string, (...a: unknown[]) => Promise<unknown>>;
    const real = api[call];
    let done = false;
    api[call] = async (...a) => {
      const r = await real(...a);
      if (!done) {
        done = true;
        newSceneAction({ skipConfirm: true });
        addCloud();
        camera.yaw = -7;
      }
      return r;
    };
  };

  it('a scene opened behind the save window is not filmed and keeps its camera', async () => {
    newSceneDuring('beginFilmExport');
    expect(await exportFlythroughAction()).toBe(false);
    expect(shots).toHaveLength(0);
    expect(calls).toEqual(['begin png scan flythrough', 'abort']);
    expect(camera.yaw).toBe(-7);
    expect(useJobStore.getState().jobs).toHaveLength(0);
    expect(fly()).toMatchObject({ exporting: false, position: 0 });
    expect(lastLog()).toMatchObject({ level: 'info', message: 'Video export was cancelled' });
  });

  it('a scene opened while a frame is written keeps its camera', async () => {
    newSceneDuring('writeFilm');
    expect(await exportFlythroughAction()).toBe(false);
    expect(shots).toHaveLength(1);
    expect(camera.yaw).toBe(-7);
    expect(fly().position).toBe(0);
  });

  it('a scene opened while a cancelled export cleans up keeps its camera', async () => {
    onShot = (n) => n === 4 && useJobStore.getState().cancelJob(fly().jobId!);
    newSceneDuring('abortFilm');
    expect(await exportFlythroughAction()).toBe(false);
    expect(camera.yaw).toBe(-7);
    expect(fly()).toMatchObject({ exporting: false, position: 0 });
  });

  it('the views cannot be edited or a second export started meanwhile', async () => {
    let second: Promise<boolean> | null = null;
    onShot = (n) => {
      if (n !== 2) return;
      addViewAction();
      turnAroundAction();
      removeViewAction(fly().views[0].id);
      playPreviewAction();
      second = exportFlythroughAction();
    };
    expect(await exportFlythroughAction()).toBe(true);
    expect(await second!).toBe(false);
    expect(fly().views).toHaveLength(2);
    expect(shots).toHaveLength(15);
  });

  it('the time left comes from the frames already made', () => {
    expect(filmStage(0, 300, 0)).toBe('Frame 1 of 300');
    expect(filmStage(100, 300, 10_000)).toBe('Frame 101 of 300, about 20 s left');
    expect(filmStage(100, 3000, 100_000)).toBe('Frame 101 of 3000, about 48 min left');
    expect(filmStage(300, 300, 10_000)).toContain('Frame 300 of 300');
  });

  it('only what is drawn counts as a change of the scene', () => {
    const before = scene().entities;
    const id = Object.keys(before)[0];
    expect(looksTheSame(before, { ...before, [id]: { ...before[id], name: 'x', expanded: false } })).toBe(true);
    expect(looksTheSame(before, { ...before, [id]: { ...before[id], visible: false } })).toBe(false);
    expect(looksTheSame(before, {})).toBe(false);
  });
});

describe('8.7 colour scale', () => {
  it('shows for a ramp only, with the name and range of the field on screen', () => {
    const id = Object.keys(scene().entities)[0];
    scene().setSelectedIds([id]);
    expect(shownColorBar()).toMatchObject({ title: 'INTENSITY', minVal: 0, maxVal: 5 });
    scene().updateCloudDisplay(id, colorModePatch(scene().entities[id], 'elevation'));
    expect(shownColorBar()).toMatchObject({ title: 'Z (M)', minVal: 0, maxVal: 9 });
    scene().updateCloudDisplay(id, { colorMode: 'uniform' });
    expect(shownColorBar()).toBeNull();
    const rgb = addCloud(true);
    scene().setSelectedIds([rgb]);
    expect(shownColorBar()).toBeNull(); // Capture drew a scale next to a cloud in its own colours
  });
});

describe('8.7 drawn in the 3D view', () => {
  it('the line goes through every view', () => {
    addAt(0);
    addAt(1);
    addAt(2);
    const path = flythroughPath(fly(), scene().sceneOrigin)!;
    expect(flythroughPath(fly(), scene().sceneOrigin)).toBe(path); // the same object until something changes
    const { line, stops } = tripShape(path);
    expect(stops).toHaveLength(3);
    fly().views.forEach((v, i) => stops[i].forEach((x, k) => expect(x).toBeCloseTo(eyeOf(v.camera)[k], 6)));
    expect(line.at(-1)).toEqual(stops[2]);
    expect(line).toHaveLength(65);
  });

  it('the frame is the 16:9 part of a wide view', () => {
    expect(filmFrameRect(2000, 900)).toEqual({ x: 200, width: 1600 });
    expect(filmFrameRect(1600, 900)).toBeNull();
    expect(filmFrameRect(800, 900)).toBeNull();
  });
});

describe('8.7 project file', () => {
  it('comes back with its views, times and pictures under new ids', async () => {
    addAt(1);
    addAt(2);
    setGapAction(0, 7);
    await settle();
    const saved = JSON.parse(JSON.stringify(flythroughToManifest(fly(), fly().pictures)));
    const back = flythroughFromManifest(saved)!;
    expect(back.trip.views.map((v) => [v.camera, v.origin])).toEqual(fly().views.map((v) => [v.camera, v.origin]));
    expect(back.trip.gaps).toEqual([7]);
    expect(back.trip.views.map((v) => back.pictures[v.picture])).toEqual(Array(2).fill('data:image/jpeg;base64,AAAA'));
    expect(new Set([...back.trip.views, ...fly().views].map((v) => v.id)).size).toBe(4);
    fly().reset();
    expect(flythroughToManifest(fly(), {})).toBeUndefined();
    expect(flythroughFromManifest(undefined)).toBeNull();
  });

  it('a view tilted past straight down comes back as straight down', () => {
    addAt(1);
    const m = JSON.parse(JSON.stringify(flythroughToManifest(fly(), {})));
    m.views[0].camera.pitch = 1.6;
    expect(flythroughFromManifest(m)!.trip.views[0].camera.pitch).toBeCloseTo((89.5 * Math.PI) / 180, 9);
  });

  it('refuses damaged views and drops anything that is not a picture', () => {
    addAt(1);
    const good = () => JSON.parse(JSON.stringify(flythroughToManifest(fly(), { [fly().views[0].picture]: 'https://x.example/a.png' })));
    expect(flythroughFromManifest(good())!.pictures).toEqual({});
    const bad: Array<(m: ReturnType<typeof good>) => void> = [
      (m) => (m.views = 'x'),
      (m) => (m.gaps = undefined),
      (m) => (m.views = Array(101).fill(m.views[0])),
      (m) => (m.views[0] = null),
      (m) => (m.views[0].camera.yaw = null),
      (m) => (m.views[0].camera.distance = 0),
      (m) => (m.views[0].camera.target = [1, 2]),
      (m) => (m.views[0].camera.projection = 'fisheye'),
      (m) => (m.views[0].origin = [1, 'a', 2]),
    ];
    for (const spoil of bad) {
      const m = good();
      spoil(m);
      expect(() => flythroughFromManifest(m)).toThrow('Malformed project');
    }
    const odd = good();
    odd.views.push(odd.views[0]);
    odd.gaps = ['x', 5, 6];
    expect(flythroughFromManifest(odd)!.trip.gaps).toEqual([3]);
  });

  it('editing the views makes the project unsaved; playing and exporting do not', () => {
    const off = trackAnnotationEdits();
    addAt(1);
    expect(scene().projectDirty).toBe(true);
    addAt(2);
    scene().setProjectState(false);
    seekPreviewAction(1);
    fly().setOptions({ fps: 60 });
    expect(scene().projectDirty).toBe(false);
    clearFlythrough();
    off();
  });
});
