import { create } from 'zustand';

/** Native objects an entity refers to (structurally a `SceneEntity`). */
export interface NativeHolder {
  /** Scene entity id (unique for the session; never reused). */
  id: string;
  cloudId: number | null;
  octreeMeta: { octreeId: number } | null;
  meshId?: number | null;
}

/** H-28: a retained native cloud version an undo / redo step can make the head again. */
export interface VersionHolder {
  /** Scene entity id the version belongs to (stale entities are ignored like `NativeHolder`s). */
  id: string;
  cloudId: number;
  version: number;
}

export interface HistoryCommand {
  id: string;
  label: string;
  timestamp: number;
  execute: () => void;
  undo: () => void;
  /**
   * H-07: the entities this command can bring back (by undo or redo) that are not in the scene now.
   * Their native cloud / octree / mesh stay alive while the command is on either stack; once it
   * leaves the history (overflow, a new command clearing redo, `clear()`), they are released.
   * A command that keeps an entity snapshot and can restore it MUST report it here, and must take
   * that snapshot when it removes the entity (not when it is created), so it never restores data
   * that was replaced, and released, while the entity was in the scene.
   */
  retains?: () => readonly NativeHolder[];
  /**
   * H-28: native cloud versions this command restores on undo / redo. They stay retained in the
   * engine while the command is on either stack and are released when it leaves the history.
   */
  retainsVersions?: () => readonly VersionHolder[];
}

interface HistoryState {
  undoStack: HistoryCommand[];
  redoStack: HistoryCommand[];
  maxEntries: number;
  executeCommand: (cmd: Omit<HistoryCommand, 'id' | 'timestamp'>) => void;
  undo: () => HistoryCommand | null;
  redo: () => HistoryCommand | null;
  clear: () => void;
  /**
   * 11.0 review S-02: opens a group. Every command recorded until the matching `endGroup` becomes
   * one undo step (one Ctrl+Z undoes a whole alignment, not each cloud it moved). Groups nest; only
   * the outermost one folds. Returns the undo-stack length the group started at.
   */
  beginGroup: () => number;
  /** Folds the commands recorded since `start` into one step named `label` (none: nothing). */
  endGroup: (start: number, label: string) => void;
}

/** One step made of `children`, redone in order and undone in reverse. */
export function compoundCommand(label: string, children: readonly HistoryCommand[]): Omit<HistoryCommand, 'id' | 'timestamp'> {
  return {
    label,
    execute: () => {
      for (const c of children) c.execute();
    },
    undo: () => {
      for (let i = children.length - 1; i >= 0; i--) children[i].undo();
    },
    retains: () => children.flatMap((c) => c.retains?.() ?? []),
    retainsVersions: () => children.flatMap((c) => c.retainsVersions?.() ?? []),
  };
}

let nextCmdId = 1;
let groupDepth = 0;
let groupHadStartCmd = false;
let groupStartCmdId: string | null = null;

/**
 * Runs a synchronous batch of store mutations as a single undo step. Prefer this over wrapping
 * `await` calls in `beginGroup`/`endGroup` so unrelated user edits made while a native job runs
 * are never folded into the job's undo step.
 */
export function runInUndoGroup<T>(label: string, fn: () => T): T {
  const h = useHistoryStore.getState();
  const start = h.beginGroup();
  try {
    return fn();
  } finally {
    useHistoryStore.getState().endGroup(start, label);
  }
}

export const useHistoryStore = create<HistoryState>((set, get) => ({
  undoStack: [],
  redoStack: [],
  maxEntries: 100,

  executeCommand: (partial) => {
    const cmd: HistoryCommand = {
      id: `cmd-${nextCmdId++}`,
      timestamp: Date.now(),
      ...partial,
    };
    cmd.execute();
    set((s) => {
      const nextUndo = [...s.undoStack, cmd];
      if (nextUndo.length > s.maxEntries) {
        nextUndo.shift();
      }
      return { undoStack: nextUndo, redoStack: [] };
    });
  },

  undo: () => {
    const { undoStack } = get();
    if (undoStack.length === 0) return null;
    const cmd = undoStack[undoStack.length - 1];
    cmd.undo();
    set((s) => ({
      undoStack: s.undoStack.slice(0, -1),
      redoStack: [...s.redoStack, cmd],
    }));
    return cmd;
  },

  redo: () => {
    const { redoStack } = get();
    if (redoStack.length === 0) return null;
    const cmd = redoStack[redoStack.length - 1];
    cmd.execute();
    set((s) => ({
      redoStack: s.redoStack.slice(0, -1),
      undoStack: [...s.undoStack, cmd],
    }));
    return cmd;
  },

  clear: () => {
    groupDepth = 0;
    groupHadStartCmd = false;
    groupStartCmdId = null;
    set({ undoStack: [], redoStack: [] });
  },

  beginGroup: () => {
    const { undoStack } = get();
    if (groupDepth === 0) {
      groupHadStartCmd = undoStack.length > 0;
      groupStartCmdId = groupHadStartCmd ? undoStack[undoStack.length - 1].id : null;
    }
    groupDepth++;
    return undoStack.length;
  },

  endGroup: (start, label) => {
    groupDepth = Math.max(0, groupDepth - 1);
    if (groupDepth > 0) return;
    const hadStart = groupHadStartCmd;
    const startId = groupStartCmdId;
    groupHadStartCmd = false;
    groupStartCmdId = null;

    const { undoStack } = get();
    // Locate the first command recorded after `beginGroup` by command id so stack overflow
    // (when `undoStack.length === maxEntries`) still folds the group cleanly.
    let from: number;
    if (hadStart && startId !== null) {
      const idx = undoStack.findIndex((c) => c.id === startId);
      from = idx >= 0 ? idx + 1 : 0;
    } else if (!hadStart) {
      from = 0;
    } else {
      from = Math.min(start, undoStack.length);
    }
    const children = undoStack.slice(from);
    if (children.length <= 1) return;
    const cmd: HistoryCommand = { id: `cmd-${nextCmdId++}`, timestamp: Date.now(), ...compoundCommand(label, children) };
    set({ undoStack: [...undoStack.slice(0, from), cmd] });
  },
}));
