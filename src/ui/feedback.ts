/**
 * 11.8: turns what the app logs into notifications a person can act on.
 *
 * Every result, warning and error goes through `sceneStore.log`; `installFeedback` shows it in plain
 * words: warnings and errors as a popup next to the 3D view, everything else as one line in the
 * status bar (12.2a, see toastStore.ts). A call site that knows more (what to undo, where the file
 * went, how to retry) says so in the log entry's `note`. The console keeps the full technical text.
 */
import {
  ENGINE_RESTARTED_ERROR_PREFIX,
  ENGINE_UNAVAILABLE_ERROR_PREFIX,
} from '@shared/engineProtocol';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useSceneStore, type LogEntry } from '@ui/stores/sceneStore';
import { notify, type LogNote, type ToastAction, type ToastInput } from '@ui/stores/toastStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';

export const SUPPORTED_FORMATS_TEXT =
  'LAS, LAZ, E57, PLY, PTX, PTS, PCD, XYZ, ASC, TXT, CSV, OBJ, STL, GLTF, GLB, DXF, SHP and ComparaNori files';

interface Explanation {
  text: string;
  hint?: string;
  /** The same call can work a moment later (a locked or moved file). */
  retry?: boolean;
  /** The computer or the engine is the cause, so the file that was being opened may be fine. */
  notTheFile?: boolean;
}

/** Engine error text → plain words. First match wins, so the specific rules come first. */
const EXPLANATIONS: ReadonlyArray<readonly [RegExp, Explanation]> = [
  [
    /Not enough free disk space/i,
    { text: 'There is not enough free disk space.', hint: 'Free some space, then try again.', retry: true, notTheFile: true },
  ],
  [
    /for writing|output file|output:|Failed (to|while) writ|Failed to create file|Could not replace|ingest spill file|Short write\b|Error writing|write error|\b(EACCES|EPERM|EBUSY|ENOSPC|EROFS)\b/i,
    {
      text: 'The file could not be written.',
      hint: 'Check that it is not open in another program and that the disk has free space, or save to another folder.',
      notTheFile: true,
    },
  ],
  [
    /Unsupported or unrecognized point cloud file extension|Unsupported mesh extension|Unsupported vector polyline/i,
    { text: 'This file type is not supported.', hint: `ComparaNori opens ${SUPPORTED_FORMATS_TEXT}.` },
  ],
  [
    /missing LASF|missing 'ply'|Invalid E57 signature|Invalid ESRI Shapefile file code/i,
    { text: 'The contents do not match the file type.', hint: 'It may be damaged, or have the wrong extension.' },
  ],
  [
    /\b(Cloud|Octree|Mesh|Raster)( ID)? not found/i,
    {
      text: 'This item is no longer in the processing engine.',
      hint: 'If the engine crashed and was restarted, open the file again to keep working with it.',
      notTheFile: true,
    },
  ],
  [
    /at least 3 numeric columns|Could not identify X, Y, Z/i,
    { text: 'No X, Y, Z columns were found.', hint: 'Each line needs at least three numbers.' },
  ],
  [/no valid triangles|missing vertices or faces/i, { text: 'The file contains no triangles.' }],
  [
    /No readable 3D scans|contains no <data3D>|No valid PTX scan|Not a PLY file \(empty\)|Empty PTX/i,
    { text: 'The file contains no scans.' },
  ],
  [
    /bad_alloc|bad allocation|out of memory|too large for this computer's memory|Array buffer allocation failed/i,
    { text: 'There is not enough free memory.', hint: 'Close other programs or remove clouds you no longer need, then try again.', retry: true, notTheFile: true },
  ],
  [
    /truncated|exceeds?\b.*(file|data)|implausible|ends before|too small|Corrupt|checksum|decompression failed|decode error|payload invalid|Malformed|^Invalid (E57|LAS|PLY|PTX)|Failed to (parse|read) E57/i,
    { text: 'The file is damaged or incomplete.', hint: 'Copy or export it again from its source.' },
  ],
  [/Unsupported ComparaNori project version|unsupported project manifest/i, { text: 'This project was saved by another version of ComparaNori.', hint: 'Open it with the version that saved it.' }],
  [
    /\bproject (file|entry|asset|manifest)|Project (is missing|entry|manifest)/i,
    { text: 'The project file is damaged or incomplete.', hint: 'Open an earlier copy of it if you have one.' },
  ],
  [/too many videos of this name/i, { text: 'This folder already has too many videos of this name.', hint: 'Choose another name or folder.' }],
  [/^Unsupported /i, { text: 'This variant of the format is not supported.', hint: 'Export the file again as LAS, LAZ, E57 or binary PLY.' }],
  [
    /^(Failed to|Cannot) open |^Failed to query file size|^(CreateFileMappingW|MapViewOfFile|mmap|fstat) failed|\b(ENOENT|EMFILE|ENFILE|EIO)\b/i,
    { text: 'The file could not be opened.', hint: 'It may have been moved, or another program may be using it.', retry: true, notTheFile: true },
  ],
];

/** Drops engine markers and the file path most native errors end with. */
function withoutNoise(raw: string): string {
  return raw
    .replace(/\[(cancelled|engine-restarted|engine-unavailable)\]\s*/g, '')
    .replace(/:?\s*(?:[A-Za-z]:[\\/]|\\\\)[^\n]*$/, '')
    .trim();
}

export function explainError(raw: string): Explanation {
  if (raw.includes(ENGINE_RESTARTED_ERROR_PREFIX.trim())) {
    return { text: 'The processing engine stopped and was restarted.', hint: 'Open the file again to keep working with it.', notTheFile: true };
  }
  if (raw.includes(ENGINE_UNAVAILABLE_ERROR_PREFIX.trim()) || /engine control channel failed|engine has no cache folder/i.test(raw)) {
    return { text: 'The processing engine is not running.', hint: 'Close ComparaNori and start it again.', notTheFile: true };
  }
  const msg = withoutNoise(raw);
  for (const [re, e] of EXPLANATIONS) if (re.test(raw) || re.test(msg)) return e;
  return { text: msg || 'Unknown error.' };
}

/** Splits "Failed to open a.las: reason" / "Clone failed: reason" into what failed and why. */
export function splitFailure(message: string): { title: string; reason: string } {
  let m = /^Failed to open (.+?): ([\s\S]+)$/.exec(message);
  if (m) return { title: `Could not open ${m[1]}`, reason: m[2] };
  m = /^(.+?) failed: ([\s\S]+)$/.exec(message);
  if (m) return { title: `${m[1]} failed`, reason: m[2] };
  return { title: 'Something went wrong', reason: message };
}

/** Removes timings and arrows meant for the console. */
export function tidyForToast(message: string): string {
  return message
    .replace(/\s*\((?:[\d.,]+ ms)\)/g, '')
    .replace(/,? in [\d.,]+ ms\b/g, '')
    .replace(/\s*->\s*/g, ' → ')
    .trim();
}

const MAX_TITLE = 96;

/** Short text becomes the title; longer text keeps its first sentence as the title when it fits. */
function titleAndBody(text: string, fallbackTitle: string): { title: string; message?: string } {
  if (text.length <= MAX_TITLE) return { title: text.replace(/\.$/, '') };
  const m = /^(.{8,96}?[.!?])\s+(\S[\s\S]*)$/.exec(text);
  return m ? { title: m[1].replace(/\.$/, ''), message: m[2] } : { title: fallbackTitle, message: text };
}

export function detailsAction(): ToastAction {
  return { label: 'Details', onClick: () => useUiPrefsStore.getState().setConsoleOpen(true, 'console') };
}

/** The notification for a log entry, or null when it only belongs in the console. */
export function toastForLog(entry: LogEntry): ToastInput | null {
  const note: LogNote = entry.note ?? {};
  if (note.quiet) return null;
  const pick = {
    ...(note.title ? { title: note.title } : {}),
    ...(note.message ? { message: note.message } : {}),
    ...(note.action ? { action: note.action } : {}),
    ...(note.key ? { key: note.key } : {}),
    ...(note.durationMs ? { durationMs: note.durationMs } : {}),
  };
  if (entry.level === 'error') {
    const { title, reason } = splitFailure(entry.message);
    const why = explainError(reason);
    return {
      kind: 'error',
      title,
      message: why.hint ? `${why.text} ${why.hint}` : why.text,
      ...pick,
      action: note.retryOnly && !why.retry ? undefined : note.action,
      secondaryAction: detailsAction(),
    };
  }
  if (entry.level === 'warn') {
    return { kind: 'warn', key: `warn:${entry.message}`, ...titleAndBody(entry.message, 'Please note'), ...pick };
  }
  if (entry.level === 'ok') {
    return { kind: 'success', ...titleAndBody(tidyForToast(entry.message), 'Done'), ...pick };
  }
  // Information shows only when the caller gave it a title.
  return note.title ? { kind: 'info', title: note.title, ...pick } : null;
}

/**
 * Undo button for the step just recorded. It undoes that step only: after other edits it says so
 * instead of silently undoing something else. Undefined when nothing was recorded.
 */
export function undoStepAction(): ToastAction | undefined {
  const stack = useHistoryStore.getState().undoStack;
  const id = stack[stack.length - 1]?.id;
  if (!id) return undefined;
  return {
    label: 'Undo',
    onClick: () => {
      const now = useHistoryStore.getState().undoStack;
      if (now[now.length - 1]?.id === id) undoWithFeedback();
      else
        notify({
          kind: 'info',
          key: 'history',
          title: 'Other changes were made since',
          message: 'Use Ctrl+Z to step back through them.',
        });
    },
  };
}

function step(dir: 'undo' | 'redo'): void {
  const { log } = useSceneStore.getState();
  const errorsBefore = useSceneStore.getState().logs.at(-1)?.id;
  const cmd = useHistoryStore.getState()[dir]();
  if (!cmd) {
    notify({ kind: 'info', key: 'history', title: dir === 'undo' ? 'Nothing to undo' : 'Nothing to redo' });
    return;
  }
  const last = useSceneStore.getState().logs.at(-1);
  if (last && last.id !== errorsBefore && last.level === 'error') return; // the step reported a failure
  const label = cmd.label.replace(/\s*->\s*/g, ' → ');
  log('info', `${dir === 'undo' ? 'Undid' : 'Redid'}: ${label}`, {
    key: 'history',
    title: `${dir === 'undo' ? 'Undid' : 'Redid'}: ${label}`,
    action:
      dir === 'undo'
        ? { label: 'Redo', onClick: redoWithFeedback }
        : { label: 'Undo', onClick: undoWithFeedback },
  });
}

export function undoWithFeedback(): void {
  step('undo');
}

export function redoWithFeedback(): void {
  step('redo');
}

/** Deletes scene items and offers the way back. */
export function deleteWithFeedback(ids: readonly string[]): void {
  const s = useSceneStore.getState();
  const present = ids.filter((id) => s.entities[id]);
  if (present.length === 0) return;
  const only = present.length === 1 ? s.entities[present[0]] : null;
  const before = Object.keys(s.entities).length;
  s.removeEntities(present);
  const removed = before - Object.keys(useSceneStore.getState().entities).length;
  const text = only
    ? `Deleted ${only.name}${removed > 1 ? ` and ${removed - 1} item${removed > 2 ? 's' : ''} in it` : ''}`
    : `Deleted ${removed} items`;
  s.log('info', text, { title: text, action: undoStepAction(), key: 'delete' });
}

/** Copies text and says whether it worked. `what` completes "Copied …". */
export async function copyWithFeedback(text: string, what: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    notify({ kind: 'success', key: 'copy', title: `Copied ${what}` });
    return true;
  } catch {
    notify({ kind: 'error', key: 'copy', title: `Could not copy ${what}`, message: 'Click inside the window and try again.' });
    return false;
  }
}

/** Note for a file that was just written: its name, its folder, and a button that shows it. */
export function savedNote(filePath: string, title?: string): LogNote {
  const cut = Math.max(filePath.lastIndexOf('\\'), filePath.lastIndexOf('/'));
  return {
    title: title ?? `Saved ${filePath.slice(cut + 1)}`,
    ...(cut > 0 ? { message: filePath.slice(0, cut) } : {}),
    action: {
      label: 'Show in Folder',
      onClick: () => {
        const missing = (): string =>
          notify({ kind: 'warn', title: 'The file is no longer there', message: filePath });
        void window.cnori.showInFolder(filePath).then((ok) => (ok ? undefined : missing()), missing);
      },
    },
  };
}

export interface OpenResult {
  name: string;
  outcome: 'opened' | 'failed' | 'cancelled';
  /** Why it failed, in plain words. */
  reason?: string;
}

/** One report for a multi-file open instead of one per file. */
export function openSummary(results: readonly OpenResult[]): { level: LogEntry['level']; title: string; message?: string } {
  const of = (o: OpenResult['outcome']): OpenResult[] => results.filter((r) => r.outcome === o);
  const list = (rs: OpenResult[]): string =>
    rs.slice(0, 3).map((r) => r.name).join(', ') + (rs.length > 3 ? ` and ${rs.length - 3} more` : '');
  const [opened, failed, cancelled] = [of('opened'), of('failed'), of('cancelled')];
  const parts: string[] = [];
  if (failed.length === 1 && failed[0].reason) parts.push(`Could not open ${failed[0].name}: ${failed[0].reason}`);
  else if (failed.length > 0) parts.push(`Could not open: ${list(failed)}.`);
  if (cancelled.length > 0) parts.push(`Cancelled: ${list(cancelled)}.`);
  const title =
    opened.length === results.length
      ? `Opened ${opened.length} files`
      : opened.length > 0
        ? `Opened ${opened.length} of ${results.length} files`
        : failed.length > 0
          ? 'No files were opened'
          : 'Opening was cancelled';
  const level = failed.length > 0 ? (opened.length > 0 ? 'warn' : 'error') : opened.length > 0 ? 'ok' : 'info';
  return { level, title, ...(parts.length > 0 ? { message: parts.join(' ') } : {}) };
}

/** Shows new log entries as notifications while `enabled()`. Returns an unsubscribe function. */
export function installFeedback(enabled: () => boolean): () => void {
  let lastId = useSceneStore.getState().logs.at(-1)?.id ?? null;
  return useSceneStore.subscribe((state) => {
    const latest = state.logs[state.logs.length - 1];
    if (!latest || latest.id === lastId) return;
    lastId = latest.id;
    if (!enabled()) return;
    const toast = toastForLog(latest);
    if (toast) notify(toast);
  });
}
