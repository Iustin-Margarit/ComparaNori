import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import { taskProgressValue } from '../src/shared/security';
import {
  deleteWithFeedback,
  explainError,
  installFeedback,
  openSummary,
  redoWithFeedback,
  savedNote,
  splitFailure,
  tidyForToast,
  toastForLog,
  undoStepAction,
  undoWithFeedback,
} from '../src/ui/feedback';
import { describeCancel, formatDuration, plainStage } from '../src/ui/format';
import { sortDropped } from '../src/ui/fileDrop';
import { ATTENTION_AFTER_MS, installTaskbarProgress, taskbarState } from '../src/ui/taskbarProgress';
import { JOB_CARD_DELAY_MS, jobCardDetail, jobCardsFor } from '../src/ui/components/ui/JobCards';
import { useHistoryStore } from '../src/ui/stores/historyStore';
import { useJobStore, type BackgroundJob } from '../src/ui/stores/jobStore';
import { useSceneStore, type LogEntry } from '../src/ui/stores/sceneStore';
import { useToastStore } from '../src/ui/stores/toastStore';
import { openFilesAction, filterOutliersSelectedAction } from '../src/ui/actions/workspaceActions';

const scene = () => useSceneStore.getState();
/** Popups, for what went wrong; `line` is the status bar's line, for what went well (12.2a). */
const toasts = () => useToastStore.getState().toasts;
const line = () => useToastStore.getState().line;
const entry = (level: LogEntry['level'], message: string, note?: LogEntry['note']): LogEntry => ({
  id: 'x',
  timestamp: '',
  level,
  message,
  ...(note ? { note } : {}),
});
const job = (p: Partial<BackgroundJob> = {}): BackgroundJob => ({
  id: 'j',
  label: 'Open a.las',
  stage: 'Decompressing LAZ chunks (parallel)',
  progress: 0,
  indeterminate: true,
  status: 'running',
  startedAt: 0,
  ...p,
});

let off: () => void = () => {};
beforeEach(() => {
  scene().resetStore();
  useJobStore.setState({ jobs: [] });
  useToastStore.getState().clearToasts();
  off = installFeedback(() => true);
});
afterEach(() => {
  off();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('11.8 plain-language errors', () => {
  it.each([
    ['Invalid LAS/LAZ file (missing LASF magic header): C:\\a b\\x.las', /do not match the file type/],
    ['Truncated LAS point data payload: C:\\x.las', /damaged or incomplete/],
    ['PCD point count exceeds the file size: C:\\x.pcd', /damaged or incomplete/],
    ['E57 CRC-32C page checksum verification failed: C:\\x.e57', /damaged or incomplete/],
    ['Could not identify X, Y, Z columns in ASCII file: C:\\n.txt', /No X, Y, Z columns/],
    ['Unsupported or unrecognized point cloud file extension: C:\\r.docx', /type is not supported/],
    ['Unsupported LAS/LAZ point data record format: 77', /variant of the format/],
    ['OBJ file contains no valid triangles', /no triangles/],
    ['Failed to open PLY for writing: C:\\x.ply', /could not be written/],
    ['Failed to open E57 output file: C:\\x.e57', /could not be written/],
    ['EPERM: operation not permitted', /could not be written/],
    ['Failed to open file: C:\\gone.las', /could not be opened/],
    ['std::bad_alloc', /not enough free memory/],
    ['[engine-restarted] crashed', /engine stopped and was restarted/],
  ])('%s', (raw, plain) => {
    const e = explainError(raw);
    expect(e.text).toMatch(plain);
    expect(`${e.text} ${e.hint ?? ''}`).not.toMatch(/C:\\/);
  });

  it('keeps an unknown reason, without the file path', () => {
    expect(explainError('Something new went wrong: C:\\data\\x.las').text).toBe('Something new went wrong');
  });

  it('names what failed, and offers Try Again only where it can work', () => {
    expect(splitFailure('Failed to open a.las: x: y')).toEqual({ title: 'Could not open a.las', reason: 'x: y' });
    const note = { action: { label: 'Try Again', onClick: () => {} }, retryOnly: true };
    expect(toastForLog(entry('error', 'Failed to open a.las: Failed to open file: C:\\a.las', note))?.action?.label).toBe('Try Again');
    const broken = toastForLog(entry('error', 'Failed to open a.las: Truncated PTX header', note));
    expect(broken?.action).toBeUndefined();
    expect(broken?.secondaryAction?.label).toBe('Details');
  });
});

describe('11.8 log entries become notifications', () => {
  it('a cancel is information, not an error', () => {
    scene().log('error', 'Failed to open a.las: [cancelled] LAS/LAZ load cancelled');
    expect(scene().logs.at(-1)).toMatchObject({ level: 'info', message: 'Opening a.las was cancelled' });
    expect(line()).toMatchObject({ kind: 'info', title: 'Opening a.las was cancelled' });
    expect(toasts()).toHaveLength(0);
    expect(describeCancel('Outlier filter failed: [cancelled] x')).toBe('Outlier filter was cancelled');
  });

  it('warnings pop up, results go to the status bar, plain information and quiet entries stay in the console', () => {
    scene().log('info', 'GPU budget: 2377 MB');
    scene().log('ok', 'x', { quiet: true });
    expect([toasts(), line()]).toEqual([[], null]);
    scene().log('ok', 'Cloned a -> b in 12.3 ms');
    expect(line()).toMatchObject({ kind: 'success', title: 'Cloned a → b' });
    expect(toasts()).toHaveLength(0);
    scene().log('warn', '"a" is hidden. Show it in the DB Tree before running operators.');
    expect(toasts().at(-1)?.kind).toBe('warn');
  });

  it('the same warning twice shows once', () => {
    scene().log('warn', 'Select something.');
    scene().log('warn', 'Select something.');
    expect(toasts()).toHaveLength(1);
    expect(tidyForToast('Saved a (12 ms).')).toBe('Saved a.');
  });

  it('shows nothing while disabled (smoke test)', () => {
    off();
    off = installFeedback(() => false);
    scene().log('error', 'x failed: y');
    expect(toasts()).toHaveLength(0);
  });

  it('a saved file offers Show in Folder and says when the file is gone', async () => {
    const showInFolder = vi.fn(async () => false);
    vi.stubGlobal('window', { cnori: { showInFolder } });
    const n = savedNote('C:\\out\\a.laz');
    expect(n).toMatchObject({ title: 'Saved a.laz', message: 'C:\\out' });
    n.action?.onClick();
    await vi.waitFor(() => expect(toasts().at(-1)?.title).toBe('The file is no longer there'));
    expect(showInFolder).toHaveBeenCalledWith('C:\\out\\a.laz');
  });
});

describe('11.8 undo, redo, delete', () => {
  it('delete says what went and Undo brings it back', () => {
    const id = scene().createGroup('Room', []);
    deleteWithFeedback([id]);
    expect(scene().entities[id]).toBeUndefined();
    const t = line();
    expect(t).toMatchObject({ title: 'Deleted Room', action: { label: 'Undo' } });
    t?.action?.onClick();
    expect(scene().entities[id]).toBeDefined();
    expect(line()).toMatchObject({ title: 'Undid: Delete Room', action: { label: 'Redo' } });
    expect(toasts()).toHaveLength(0);
  });

  it('an old Undo button never undoes a later edit', () => {
    const a = scene().createGroup('A', []);
    const undoA = undoStepAction();
    const b = scene().createGroup('B', []);
    undoA?.onClick();
    expect(scene().entities[a]).toBeDefined();
    expect(scene().entities[b]).toBeDefined();
    expect(line()?.title).toBe('Other changes were made since');
  });

  it('says when there is nothing left', () => {
    undoWithFeedback();
    expect(line()?.title).toBe('Nothing to undo');
    redoWithFeedback();
    expect(line()?.title).toBe('Nothing to redo');
  });

  it('does not claim success when the step reports a failure', () => {
    useHistoryStore.getState().executeCommand({
      label: 'Edit',
      execute: () => {},
      undo: () => scene().log('error', 'Undo "Edit" is not possible: gone'),
    });
    undoWithFeedback();
    expect(line()).toBeNull();
    expect(toasts()).toHaveLength(1);
  });
});

describe('11.8 progress card', () => {
  it('waits before it shows, and leaves a first load to the welcome card', () => {
    const j = job({ kind: 'open' });
    expect(jobCardsFor([j], JOB_CARD_DELAY_MS - 1, false)).toHaveLength(0);
    expect(jobCardsFor([j], JOB_CARD_DELAY_MS, false)).toHaveLength(1);
    expect(jobCardsFor([j], JOB_CARD_DELAY_MS, true)).toHaveLength(0);
    expect(jobCardsFor([job({ status: 'done' })], 9999, false)).toHaveLength(0);
  });

  it('describes the work in plain words', () => {
    const batch = { index: 2, total: 5, cancelRest: () => {} };
    expect(jobCardDetail(job({ batch }), 12_400)).toBe('File 2 of 5 · Reading the file · 12 s');
    expect(jobCardDetail(job(), 1000)).toBe('Reading the file');
    expect(plainStage('Building additive LOD hierarchy (parallel)')).toBe('Preparing the 3D view');
    expect(plainStage('Writing scan.laz...')).toBe('Writing scan.laz');
    expect(plainStage('Exporting 2/3: a.laz')).toBe('Exporting 2/3: a.laz');
    expect([formatDuration(84.2), formatDuration(5100), formatDuration(65_000), formatDuration(120_000)]).toEqual([
      '84 ms', '5.1 s', '1 min 5 s', '2 min',
    ]);
  });
});

describe('11.8 taskbar button', () => {
  it('shows real progress only', () => {
    expect(taskbarState([job()], 500)).toBeNull();
    expect(taskbarState([job()], 2000)).toBe('busy');
    expect(taskbarState([job({ indeterminate: false, progress: 0.426 })], 2000)).toBe(0.43);
    expect([taskProgressValue(null), taskProgressValue('busy'), taskProgressValue(3)]).toEqual([-1, 2, 1]);
    expect(() => taskProgressValue('x')).toThrow();
    expect(() => taskProgressValue(Number.NaN)).toThrow();
  });

  it('clears and asks for attention once when a long job ends', () => {
    vi.useFakeTimers();
    const sent: unknown[][] = [];
    const stop = installTaskbarProgress((...a) => sent.push(a), () => true);
    const id = useJobStore.getState().startJob('Long');
    vi.advanceTimersByTime(ATTENTION_AFTER_MS + 500);
    useJobStore.getState().finishJob(id);
    vi.advanceTimersByTime(2000);
    expect(sent).toEqual([['busy', false], [null, true]]);
    stop();
  });
});

describe('11.8 dropped files', () => {
  it('sorts out what cannot be opened and says why', () => {
    const f = (name: string, isFolder = false) => ({ name, isFolder });
    expect(sortDropped([f('a.LAS'), f('b.cnoriproj')])).toEqual({ openable: [true, true], problem: null });
    const mixed = sortDropped([f('a.las'), f('report.docx')]);
    expect(mixed.openable).toEqual([true, false]);
    expect(mixed.problem?.title).toBe('report.docx cannot be opened');
    expect(sortDropped([f('scans.las', true)]).problem?.message).toMatch(/files inside the folder/);
  });
});

describe('11.8 opening files', () => {
  const stubEngine = (load: (p: string) => Promise<unknown>) =>
    vi.stubGlobal('window', {
      cnori: { bindNextCall: () => {}, probePointFile: async () => ({ streamable: false }), loadCloud: load },
    });

  it('several files report once, with the reason, and Cancel All skips the rest', async () => {
    stubEngine(async (p) => {
      if (p.endsWith('b.las')) {
        const j = useJobStore.getState().jobs[0];
        expect(j.batch).toMatchObject({ index: 2, total: 4 });
        j.batch?.cancelRest();
        throw new Error('[cancelled] LAS/LAZ load cancelled');
      }
      throw new Error('Truncated LAS point data payload: C:\\a.las');
    });
    await openFilesAction(['C:\\a.las', 'C:\\b.las', 'C:\\c.las', 'C:\\d.las']);
    expect(toasts()).toHaveLength(1);
    expect(toasts()[0]).toMatchObject({
      kind: 'error',
      title: 'No files were opened',
      message: 'Could not open a.las: The file is damaged or incomplete. Cancelled: b.las, c.las, d.las.',
    });
    expect(useJobStore.getState().jobs).toHaveLength(2); // c and d never started
  });

  it('words the summary by outcome', () => {
    const r = (name: string, outcome: 'opened' | 'failed' | 'cancelled') => ({ name, outcome });
    expect(openSummary([r('a', 'opened'), r('b', 'opened')])).toEqual({ level: 'ok', title: 'Opened 2 files' });
    expect(openSummary([r('a', 'opened'), r('b', 'failed')])).toMatchObject({ level: 'warn', title: 'Opened 1 of 2 files' });
    expect(openSummary([r('a', 'cancelled'), r('b', 'cancelled')])).toMatchObject({ level: 'info', title: 'Opening was cancelled' });
  });

  it('an operator without a cloud says so once and offers to open one', async () => {
    await filterOutliersSelectedAction({ method: 'sor' });
    expect(toasts()).toHaveLength(1);
    expect(toasts()[0]).toMatchObject({ kind: 'warn', title: 'Open a point cloud first to filter it', action: { label: 'Open File…' } });
  });
});

describe('11.8 wiring', () => {
  const read = (p: string) => fs.readFileSync(p, 'utf8');
  it('Show in Folder reveals only files this session wrote', () => {
    const main = read('src/main/index.ts');
    expect(main).toMatch(/!writtenPaths\.has\(abs\)[^\n]*return false/);
    expect(main.match(/recordWritten\(/g)?.length).toBeGreaterThanOrEqual(8);
  });
  it('one word for stopping a job', () => {
    expect(read('src/ui/components/StatusBar.tsx')).not.toContain('ABORT');
  });
});
