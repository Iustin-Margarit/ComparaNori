/** Phase 8.7: what the Video panel does: views, preview and export. */
import { CadCamera } from '@engine/camera/cadCamera';
import {
  applyViewToCamera,
  cameraIsAt,
  turnAroundViews,
  viewOfCamera,
  type CameraView,
} from '@engine/film/cameraPath';
import { VideoFileEncoder } from '@engine/film/videoFrameEncoder';
import { yieldToEventLoop } from '@engine/yieldToEventLoop';
import { CANCELLED_ERROR_PREFIX } from '@shared/engineProtocol';
import type { ViewportEngine } from '@engine/viewportEngine';
import { focusDockPanel } from '@ui/dockApi';
import { savedNote, undoStepAction } from '@ui/feedback';
import { formatDuration } from '@ui/format';
import {
  cameraInFrame,
  clampGap,
  filmFrameCount,
  filmWidth,
  flythroughBlockReason,
  flythroughPath,
  MAX_FLYTHROUGH_VIEWS,
  newPictureKey,
  newViewId,
  tripSeconds,
  useFlythroughStore,
  type FlythroughView,
} from '@ui/stores/flythroughStore';
import { useJobStore } from '@ui/stores/jobStore';
import { isEntityEffectivelyVisible, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { getViewportEngine, shownColorBar } from '@ui/actions/workspaceActions';

/** The small pictures in the list: 16:9 like the video, sharp on a high-density screen. */
const PICTURE_WIDTH = 256;
const PICTURE_HEIGHT = 144;
/** Longest wait for the detail of one frame of the video. */
const FRAME_SETTLE_MS = 10_000;
const PICTURE_SETTLE_MS = 1_500;
/** How often the 3D view follows while a video is made. */
const FOLLOW_MS = 500;

const fly = () => useFlythroughStore.getState();
const scene = () => useSceneStore.getState();
const sceneIsEmpty = (): boolean => Object.keys(scene().entities).length === 0;

export function openVideoPanelAction(): void {
  focusDockPanel('video');
}

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

function newView(camera: CameraView): FlythroughView {
  const origin = scene().sceneOrigin;
  return { id: newViewId(), camera, origin: origin ? [...origin] : null, picture: newPictureKey() };
}

/** Pictures and videos are drawn on the same canvas, so they take turns. */
let pictures: Promise<void> = Promise.resolve();

/** Takes the pictures one after the other, in the background; a view without one shows its number. */
function takePictures(views: readonly FlythroughView[]): void {
  pictures = pictures.then(() => takeThem(views));
}

async function takeThem(views: readonly FlythroughView[]): Promise<void> {
  for (const v of views) {
    const engine = getViewportEngine();
    if (!engine || fly().exporting) return;
    if (!fly().views.some((o) => o.picture === v.picture)) continue; // removed meanwhile
    const camera = new CadCamera();
    applyViewToCamera(camera, cameraInFrame(v, scene().sceneOrigin));
    try {
      const { canvas } = await engine.renderFilmFrame({
        camera,
        width: PICTURE_WIDTH,
        height: PICTURE_HEIGHT,
        settleMs: PICTURE_SETTLE_MS,
      });
      fly().setPicture(v.picture, canvas.toDataURL('image/jpeg', 0.8));
    } catch {
      return; // the 3D view is restarting: the list works without pictures
    }
  }
}

/** The camera as it is now, or null (with a message) when there is nothing to look at. */
function currentCamera(): CameraView | null {
  const engine = getViewportEngine();
  if (!engine || sceneIsEmpty()) {
    scene().log('warn', 'Open a file first, then add views of it.', { title: 'There is nothing to film yet', message: 'Open a file first.' });
    return null;
  }
  return viewOfCamera(engine.camera);
}

/** The preview stands on this view: the camera is there. */
function markPosition(index: number): void {
  useFlythroughStore.setState({ position: currentPath()?.times[index] ?? 0 });
}

export function addViewAction(): void {
  const camera = currentCamera();
  const { views, gaps, edit, exporting } = fly();
  if (!camera || exporting) return;
  if (views.length >= MAX_FLYTHROUGH_VIEWS) {
    scene().log('warn', `A video can have at most ${MAX_FLYTHROUGH_VIEWS} views.`);
    return;
  }
  stopPreviewAction();
  const v = newView(camera);
  edit(`Add View ${views.length + 1}`, { views: [...views, v], gaps });
  markPosition(views.length);
  takePictures([v]);
}

export function replaceViewAction(id: string): void {
  const camera = currentCamera();
  const { views, edit, exporting } = fly();
  const index = views.findIndex((v) => v.id === id);
  if (!camera || exporting || index < 0) return;
  stopPreviewAction();
  const v = { ...newView(camera), id };
  edit(`Update View ${index + 1}`, { views: views.map((o) => (o.id === id ? v : o)) });
  markPosition(index);
  takePictures([v]);
}

export function removeViewAction(id: string): void {
  const { views, gaps, edit, exporting } = fly();
  const index = views.findIndex((v) => v.id === id);
  if (exporting || index < 0) return;
  stopPreviewAction();
  edit(`Remove View ${index + 1}`, { views: views.filter((v) => v.id !== id), gaps: gaps.filter((_, i) => i !== index) });
  const title = `Removed view ${index + 1}`;
  scene().log('info', title, { title, key: 'video-view', action: undoStepAction() });
}

/** Swaps a view with its neighbour. The times between places stay where they are. */
export function moveViewAction(id: string, by: -1 | 1): void {
  const { views, edit, exporting } = fly();
  const from = views.findIndex((v) => v.id === id);
  const to = from + by;
  if (exporting || from < 0 || to < 0 || to >= views.length) return;
  stopPreviewAction();
  const next = [...views];
  [next[from], next[to]] = [next[to], next[from]];
  edit(`Move View ${from + 1}`, { views: next });
}

/** Replaces the views with one circle around the middle of the current view. */
export function turnAroundAction(): void {
  const camera = currentCamera();
  const { views, edit, exporting } = fly();
  if (!camera || exporting) return;
  stopPreviewAction();
  const next = turnAroundViews(camera).map(newView);
  // A circle at one speed, so the video can repeat without a stop.
  edit('Turn Around the Scene', { views: next, gaps: next.slice(1).map(() => 4), gentle: false });
  markPosition(0);
  if (views.length > 0) {
    scene().log('info', 'Replaced the views with a full circle around the scene.', {
      title: 'Replaced your views with a full circle',
      key: 'video-view',
      action: undoStepAction(),
    });
  }
  takePictures(next);
}

export function setGapAction(index: number, seconds: number): void {
  const { gaps, edit, exporting } = fly();
  const s = clampGap(seconds);
  if (exporting || gaps[index] === undefined || gaps[index] === s) return;
  edit(`Change Time After View ${index + 1}`, { gaps: gaps.map((g, i) => (i === index ? s : g)) });
}

/** Makes the whole video this long, keeping the proportions between the views. */
export function setTripSecondsAction(seconds: number): void {
  const { gaps, edit, exporting } = fly();
  const now = tripSeconds(gaps);
  if (exporting || now <= 0 || !(seconds > 0) || Math.abs(seconds - now) < 0.005) return;
  edit('Change Video Length', { gaps: gaps.map((g) => clampGap((g * seconds) / now)) });
}

export function setGentleAction(gentle: boolean): void {
  if (!fly().exporting) fly().edit(gentle ? 'Start and Stop Slowly' : 'Keep One Speed', { gentle });
}

// ---------------------------------------------------------------------------------------------
// Preview
// ---------------------------------------------------------------------------------------------

function showOnScreen(engine: ViewportEngine, view: CameraView): void {
  applyViewToCamera(engine.camera, view);
  if (scene().projection !== view.projection) scene().setProjection(view.projection);
}

const currentPath = () => flythroughPath(fly(), scene().sceneOrigin);

export function goToViewAction(id: string): void {
  const engine = getViewportEngine();
  const { views, exporting } = fly();
  const index = views.findIndex((v) => v.id === id);
  if (!engine || exporting || index < 0) return;
  stopPreviewAction();
  showOnScreen(engine, cameraInFrame(views[index], scene().sceneOrigin));
  markPosition(index);
}

/** Moves the preview to a time (the slider). */
export function seekPreviewAction(seconds: number): void {
  const engine = getViewportEngine();
  const path = currentPath();
  if (!engine || !path || fly().exporting) return;
  stopPreviewAction();
  const position = Math.min(path.duration, Math.max(0, seconds));
  showOnScreen(engine, path.at(position));
  useFlythroughStore.setState({ position });
}

let frame = 0;

export function stopPreviewAction(): void {
  if (!fly().playing) return;
  cancelAnimationFrame(frame);
  useFlythroughStore.setState({ playing: false });
}

/**
 * Plays the trip in the 3D view. It ends by itself, with Stop or Esc, or as soon as the camera is
 * moved by anything else: whoever takes the mouse gets the camera.
 */
export function playPreviewAction(): void {
  const s = fly();
  if (s.playing || s.exporting || flythroughBlockReason(s, sceneIsEmpty())) return;
  const path = currentPath();
  if (!path) return;
  let position = s.position >= path.duration - 0.05 ? 0 : s.position;
  let last: number | null = null;
  let shown: CameraView | null = null;
  useFlythroughStore.setState({ playing: true, position });
  const tick = (now: number): void => {
    const engine = getViewportEngine();
    if (!fly().playing) return;
    if (!engine || currentPath() !== path || (shown && !cameraIsAt(engine.camera, shown))) {
      useFlythroughStore.setState({ playing: false });
      return;
    }
    position = Math.min(path.duration, position + (last === null ? 0 : (now - last) / 1000));
    last = now;
    shown = path.at(position);
    showOnScreen(engine, shown);
    const done = position >= path.duration;
    useFlythroughStore.setState({ position, playing: !done });
    if (!done) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------------------------

/** "Frame 120 of 360, about 2 min left". The time comes from the frames already made. */
export function filmStage(done: number, total: number, elapsedMs: number): string {
  const text = `Frame ${Math.min(done + 1, total)} of ${total}`;
  if (done < 10 || elapsedMs < 3000) return text;
  const left = Math.ceil((elapsedMs / done) * (total - done) / 1000);
  return `${text}, about ${left < 90 ? `${left} s` : `${Math.round(left / 60)} min`} left`;
}

function filmName(): string {
  const { entities, rootOrder, currentProjectPath } = scene();
  const name = currentProjectPath?.split(/[\\/]/).pop() ?? entities[rootOrder[0]]?.name ?? '';
  const base = name.replace(/\.[a-z0-9]{1,9}$/i, '').trim();
  return base ? `${base} flythrough` : 'flythrough';
}

let running: { stop: () => void; sceneGone: boolean } | null = null;

/** Whether two states of the scene draw the same picture (names and folders do not matter). */
export function looksTheSame(a: Readonly<Record<string, SceneEntity>>, b: Readonly<Record<string, SceneEntity>>): boolean {
  if (a === b) return true;
  const drawn = (all: Readonly<Record<string, SceneEntity>>): SceneEntity[] =>
    Object.values(all).filter((e) => e.kind !== 'group' && isEntityEffectivelyVisible(all, e.id));
  const [before, after] = [drawn(a), drawn(b)];
  return (
    before.length === after.length &&
    before.every((e) => {
      const o = b[e.id];
      return (
        o !== undefined &&
        after.includes(o) &&
        o.transform === e.transform &&
        o.display === e.display &&
        o.meshDisplay === e.meshDisplay &&
        o.meshVersion === e.meshVersion &&
        o.octreeMeta === e.octreeMeta
      );
    })
  );
}

async function pngBytes(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/png'));
  if (!blob) throw new Error('The picture could not be encoded');
  return new Uint8Array(await blob.arrayBuffer());
}

/**
 * Makes the video frame by frame, each with the detail it needs, however long that takes: the speed
 * of this computer changes how long the export runs, never how the video looks.
 */
export async function exportFlythroughAction(): Promise<boolean> {
  const { options, gaps, exporting } = fly();
  const reason = flythroughBlockReason(fly(), sceneIsEmpty());
  const engine = getViewportEngine();
  const { views, gentle } = fly();
  if (exporting) return false;
  if (reason || !engine) {
    scene().log('warn', reason || 'The 3D view is not ready yet.');
    return false;
  }
  stopPreviewAction();
  const { format, height, fps } = options;
  const width = filmWidth(height);
  const total = filmFrameCount(tripSeconds(gaps), fps);
  const colorBar = options.showColorBar ? shownColorBar() : null;
  const retry = { label: 'Try Again', onClick: () => void exportFlythroughAction() };

  useFlythroughStore.setState({ exporting: true });
  let token: string | null = null;
  let jid: string | null = null;
  let encoder: VideoFileEncoder | null = null;
  const before = viewOfCamera(engine.camera);
  const positionBefore = fly().position;
  let stopped = false;
  // From here to the end of the clean-up: a project can finish opening behind the save window too.
  const run = { stop: () => { stopped = true; }, sceneGone: false };
  running = run;
  /** After every wait: what follows would film the new scene or move its camera. */
  const checkStopped = (): void => {
    if (stopped) throw new Error(`${CANCELLED_ERROR_PREFIX}Video export stopped`);
  };
  try {
    token = await window.cnori.beginFilmExport(format, filmName());
    if (token === null) return false;
    const film = token;
    checkStopped();
    const jobs = useJobStore.getState();
    jid = jobs.startJob(format === 'webm' ? 'Export video' : 'Export images', filmStage(0, total, 0), run.stop);
    jobs.updateJob(jid, { progress: 0 });
    useFlythroughStore.setState({ jobId: jid });
    if (format === 'webm') {
      encoder = await VideoFileEncoder.create({ width, height, fps }, total, (at, bytes) => window.cnori.writeFilm(film, at, bytes));
    }

    await pictures;
    engine.setFilming(true);
    const camera = new CadCamera();
    const entities = scene().entities;
    const t0 = performance.now();
    let followed = -Infinity;
    let coarse = 0;
    for (let i = 0; i < total; ++i) {
      checkStopped();
      // Of the trip as it was at the start, in the scene frame of now.
      const path = flythroughPath({ views, gaps, gentle }, scene().sceneOrigin);
      if (!path) break;
      const view = path.at(i / fps);
      applyViewToCamera(camera, view);
      const shot = await engine.renderFilmFrame({
        camera,
        width,
        height,
        settleMs: FRAME_SETTLE_MS,
        stopped: () => stopped,
        showTriad: options.showTriad,
        colorBar,
      });
      checkStopped();
      if (!shot.complete) coarse += 1;
      if (encoder) await encoder.add(shot.canvas, i);
      else await window.cnori.writeFilm(film, i + 1, await pngBytes(shot.canvas));
      checkStopped();

      const now = performance.now();
      if (now - followed >= FOLLOW_MS) {
        followed = now;
        showOnScreen(engine, view);
        engine.renderFrameNow();
        useFlythroughStore.setState({ position: i / fps });
        jobs.updateJob(jid, { progress: (i + 1) / total, stage: filmStage(i + 1, total, now - t0) });
      }
      await yieldToEventLoop(); // clicks (Cancel) and other tasks get their turn
    }
    jobs.updateJob(jid, { stage: 'Finishing the file' });
    await encoder?.finish();
    checkStopped();
    const saved = await window.cnori.commitFilm(film);
    token = null;
    jobs.finishJob(jid);

    const size = `${width}x${height}, ${total} frames, ${formatDuration(performance.now() - t0)}`;
    const note = savedNote(saved, format === 'webm' ? undefined : `Saved ${total} images`);
    const doubts: string[] = [];
    if (coarse > 0) {
      doubts.push(
        `${coarse} of ${total} frames show less detail than they should: graphics memory or time ran out. A smaller size or fewer visible clouds help.`
      );
    }
    if (!looksTheSame(entities, scene().entities)) doubts.push('The scene was changed during the export, so it changes in the result too.');
    if (doubts.length > 0) {
      const text = doubts.join(' ');
      scene().log('warn', `Exported the flythrough (${size}) -> ${saved}. ${text}`, { ...note, message: text, durationMs: 15_000 });
    } else {
      scene().log('ok', `Exported the flythrough (${size}) -> ${saved}`, note);
    }
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (jid) useJobStore.getState().failJob(jid, msg);
    scene().log('error', `Video export failed: ${msg}`, { action: retry });
    return false;
  } finally {
    encoder?.close();
    if (token !== null) await window.cnori.abortFilm(token).catch(() => {});
    running = null;
    engine.setFilming(false);
    const now = getViewportEngine();
    if (jid && now && !run.sceneGone) {
      showOnScreen(now, before);
      useFlythroughStore.setState({ position: positionBefore });
    }
    useFlythroughStore.setState({ exporting: false, jobId: null });
  }
}

/** The scene is being replaced: nothing of the trip may outlive it. */
export function clearFlythrough(): void {
  stopPreviewAction();
  if (running) {
    running.sceneGone = true;
    running.stop();
  }
  useFlythroughStore.getState().reset();
}
