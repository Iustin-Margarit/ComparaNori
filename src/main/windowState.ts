/**
 * Persistent main-window bounds & maximized state stored in `userData/window-state.json`.
 *
 * First launch defaults to maximized (`isMaximized: true`) so the 3D CAD studio fills the
 * monitor cleanly while keeping the OS taskbar visible. Subsequent launches restore the user's
 * last normal bounds (when still visible on an attached display) and maximized state.
 */
import fs from 'node:fs';
import path from 'node:path';

export interface DisplayRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface WindowState {
  width: number;
  height: number;
  x?: number;
  y?: number;
  isMaximized: boolean;
}

export const MIN_WINDOW_WIDTH = 1024;
export const MIN_WINDOW_HEIGHT = 640;

export const DEFAULT_WINDOW_STATE: Readonly<WindowState> = {
  width: 1520,
  height: 920,
  isMaximized: true,
};

function finiteInt(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : undefined;
}

/**
 * Returns true if at least a 120×80 px portion of `rect` overlaps any connected display's workArea,
 * so a window previously left on a disconnected external monitor never opens off-screen.
 */
export function isRectVisibleOnAnyDisplay(
  rect: DisplayRect,
  displays: readonly DisplayRect[]
): boolean {
  if (displays.length === 0) return true;
  for (const d of displays) {
    const overlapW = Math.min(rect.x + rect.width, d.x + d.width) - Math.max(rect.x, d.x);
    const overlapH = Math.min(rect.y + rect.height, d.y + d.height) - Math.max(rect.y, d.y);
    if (overlapW >= 120 && overlapH >= 80) return true;
  }
  return false;
}

export function parseWindowState(
  raw: string | null | undefined,
  displays: readonly DisplayRect[] = []
): WindowState {
  if (!raw) return { ...DEFAULT_WINDOW_STATE };
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') return { ...DEFAULT_WINDOW_STATE };
    const width = Math.max(MIN_WINDOW_WIDTH, finiteInt(parsed.width) ?? DEFAULT_WINDOW_STATE.width);
    const height = Math.max(MIN_WINDOW_HEIGHT, finiteInt(parsed.height) ?? DEFAULT_WINDOW_STATE.height);
    const isMaximized =
      typeof parsed.isMaximized === 'boolean' ? parsed.isMaximized : DEFAULT_WINDOW_STATE.isMaximized;
    const x = finiteInt(parsed.x);
    const y = finiteInt(parsed.y);
    if (
      x !== undefined &&
      y !== undefined &&
      isRectVisibleOnAnyDisplay({ x, y, width, height }, displays)
    ) {
      return { width, height, x, y, isMaximized };
    }
    return { width, height, isMaximized };
  } catch {
    return { ...DEFAULT_WINDOW_STATE };
  }
}

export function loadWindowState(
  filePath: string,
  displays: readonly DisplayRect[] = []
): WindowState {
  try {
    return parseWindowState(fs.readFileSync(filePath, 'utf8'), displays);
  } catch {
    return { ...DEFAULT_WINDOW_STATE };
  }
}

export function saveWindowState(filePath: string, state: WindowState): void {
  try {
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    const tmp = `${filePath}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(state, null, 2), 'utf8');
    fs.renameSync(tmp, filePath);
  } catch {
    // Best-effort persistence: never block window close on a read-only profile.
  }
}
