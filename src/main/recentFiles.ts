/**
 * Phase 10.3: H-23-safe recent files persistence owned exclusively by the Electron main process.
 *
 * Security invariant:
 *  - Only paths returned by main's own Open File dialog or validated drag-and-drop are ever
 *    recorded into `recent-files.json`.
 *  - When the renderer asks to open a recent file (`OPEN_RECENT_FILE`), main NEVER trusts the
 *    renderer's string directly: it checks that the normalized path matches an entry stored in
 *    `recent-files.json` AND still exists as a regular file on disk, and only then grants the
 *    stored path to the native engine.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import type { RecentFileEntry } from '@shared/ipc';
import { isGrantableDropPath, requireString } from '@shared/security';

export const MAX_RECENT_FILES = 8;

interface StoredRecentRow {
  path: string;
  openedAt: number;
}

function normalizeKey(p: string, caseInsensitive: boolean): string {
  const norm = path.normalize(p);
  return caseInsensitive ? norm.toLowerCase() : norm;
}

function toEntry(filePath: string, openedAt: number): RecentFileEntry {
  const name = path.basename(filePath);
  const ext = path.extname(filePath).replace(/^\./, '').toLowerCase();
  return { path: filePath, name, ext, openedAt };
}

export class RecentFilesStore {
  private readonly storeFile: string;
  private readonly maxItems: number;
  private readonly caseInsensitive: boolean;
  private writeChain: Promise<void> = Promise.resolve();

  constructor(
    storeFile: string,
    maxItems = MAX_RECENT_FILES,
    caseInsensitive = process.platform === 'win32'
  ) {
    this.storeFile = storeFile;
    this.maxItems = Math.max(1, maxItems);
    this.caseInsensitive = caseInsensitive;
  }

  private async readRows(): Promise<StoredRecentRow[]> {
    try {
      const raw = await fs.readFile(this.storeFile, 'utf8');
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      const out: StoredRecentRow[] = [];
      const seen = new Set<string>();
      for (const item of parsed) {
        if (!item || typeof item !== 'object') continue;
        const p = (item as { path?: unknown }).path;
        const openedAt = (item as { openedAt?: unknown }).openedAt;
        if (!isGrantableDropPath(p) || !path.isAbsolute(p)) continue;
        const key = normalizeKey(p, this.caseInsensitive);
        if (seen.has(key)) continue;
        seen.add(key);
        out.push({
          path: p,
          openedAt: typeof openedAt === 'number' && Number.isFinite(openedAt) ? openedAt : 0,
        });
        if (out.length >= this.maxItems) break;
      }
      return out;
    } catch {
      return [];
    }
  }

  private async writeRows(rows: readonly StoredRecentRow[]): Promise<void> {
    const dir = path.dirname(this.storeFile);
    await fs.mkdir(dir, { recursive: true });
    const tmp = `${this.storeFile}.${process.pid}.${Date.now()}.tmp`;
    await fs.writeFile(tmp, JSON.stringify(rows, null, 2), 'utf8');
    await fs.rename(tmp, this.storeFile);
  }

  private enqueue(fn: () => Promise<void>): Promise<void> {
    const next = this.writeChain.then(fn, fn);
    this.writeChain = next.catch(() => {});
    return next;
  }

  /** Records trusted paths opened via dialog or validated drop. */
  async record(paths: readonly string[], now = Date.now()): Promise<void> {
    const valid = paths.filter((p) => isGrantableDropPath(p) && path.isAbsolute(p));
    if (valid.length === 0) return;
    await this.enqueue(async () => {
      const existing = await this.readRows();
      const next: StoredRecentRow[] = [];
      const seen = new Set<string>();
      for (let i = valid.length - 1; i >= 0; --i) {
        const p = valid[i];
        const key = normalizeKey(p, this.caseInsensitive);
        if (seen.has(key)) continue;
        seen.add(key);
        next.push({ path: p, openedAt: now });
      }
      for (const row of existing) {
        const key = normalizeKey(row.path, this.caseInsensitive);
        if (seen.has(key)) continue;
        seen.add(key);
        next.push(row);
        if (next.length >= this.maxItems) break;
      }
      await this.writeRows(next.slice(0, this.maxItems));
    });
  }

  /** Returns recent files that still exist as regular files on disk. */
  async list(): Promise<RecentFileEntry[]> {
    await this.writeChain;
    const rows = await this.readRows();
    const alive: RecentFileEntry[] = [];
    for (const row of rows) {
      try {
        if ((await fs.stat(row.path)).isFile()) {
          alive.push(toEntry(row.path, row.openedAt));
        }
      } catch {
        // File was deleted or moved; omit from UI list.
      }
    }
    return alive;
  }

  /**
   * H-23 allowlist check: returns the stored trusted path ONLY if `requestedPath` matches a
   * persisted entry in `recent-files.json` AND still exists as a regular file on disk.
   */
  async resolveTrusted(requestedPath: string): Promise<string | null> {
    if (!isGrantableDropPath(requestedPath) || !path.isAbsolute(requestedPath)) return null;
    await this.writeChain;
    const rows = await this.readRows();
    const targetKey = normalizeKey(requestedPath, this.caseInsensitive);
    const match = rows.find((r) => normalizeKey(r.path, this.caseInsensitive) === targetKey);
    if (!match) return null;
    try {
      if ((await fs.stat(match.path)).isFile()) {
        return match.path;
      }
    } catch {
      return null;
    }
    return null;
  }

  /** BL-143: a file that could not be opened is not offered again. */
  async forget(filePath: string): Promise<void> {
    const key = normalizeKey(filePath, this.caseInsensitive);
    await this.enqueue(async () => {
      const rows = await this.readRows();
      const kept = rows.filter((r) => normalizeKey(r.path, this.caseInsensitive) !== key);
      if (kept.length < rows.length) await this.writeRows(kept);
    });
  }

  async clear(): Promise<void> {
    await this.enqueue(async () => {
      await this.writeRows([]);
    });
  }
}

/**
 * 10.3 review #8: Pure factory for the main-process `OPEN_RECENT_FILE` IPC handler so tests can
 * verify the exact handler wiring directly (refusing unrecorded paths without ever granting read
 * access to the native engine).
 */
export function createOpenRecentFileHandler(
  recentFiles: Pick<RecentFilesStore, 'resolveTrusted' | 'record'>,
  grantRead: (paths: readonly string[]) => Promise<void> | void,
  isSmokeTest = false
): (filePathArg: unknown) => Promise<string | null> {
  return async (filePathArg: unknown): Promise<string | null> => {
    const requested = requireString(filePathArg, 'filePath', 32_767);
    const trusted = await recentFiles.resolveTrusted(requested);
    if (!trusted) return null;
    await grantRead([trusted]);
    if (!isSmokeTest) {
      await recentFiles.record([trusted]).catch(() => {});
    }
    return trusted;
  };
}
