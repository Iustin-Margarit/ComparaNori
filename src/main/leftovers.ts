/**
 * 12.1b: files the app itself left unfinished: the engine's partial exports next to the user's file,
 * and the temporary folders a project is packed from or unpacked into. Everything is recognised by a
 * name that holds the id of the process that made it, so nothing else is ever touched.
 */
import { readdirSync, rmSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { PROJECT_OPEN_DIR, PROJECT_SAVE_DIR } from '@shared/appIdentity';
import { isProcessAlive } from './cnoriCache';

/** The engine writes `.<name>.<pid>-<n>.cnori-tmp<ext>` beside the file it will replace (file_io.cpp). */
export function isPartialExportOf(fileName: string, pid: number): boolean {
  const m = /^\..+\.(\d+)-\d+\.cnori-tmp(\.[^.]*)?$/.exec(fileName);
  return m !== null && Number(m[1]) === pid;
}

/** Deletes what engine process `pid` (gone, or being killed) left unfinished in `dirs`. */
export function removePartialExports(dirs: Iterable<string>, pid: number): string[] {
  const removed: string[] = [];
  for (const dir of new Set(dirs)) {
    let names: string[];
    try {
      names = readdirSync(dir);
    } catch {
      continue; // folder gone or unreadable
    }
    for (const name of names) {
      if (!isPartialExportOf(name, pid)) continue;
      const file = path.join(dir, name);
      try {
        rmSync(file, { force: true, maxRetries: 5, retryDelay: 40 });
        removed.push(file);
      } catch (err) {
        console.warn(`[ComparaNori] Could not remove the unfinished file ${file}:`, err);
      }
    }
  }
  return removed;
}

/** `prefix` for `fs.mkdtemp`: the folder says which process made it. */
export const projectDirPrefix = (kind: typeof PROJECT_SAVE_DIR | typeof PROJECT_OPEN_DIR, pid = process.pid): string =>
  `${kind}${pid}-`;

/** At startup: deletes project folders whose app process ended without cleaning up (crash, power cut). */
export async function removeStaleProjectDirs(
  tmpDir: string,
  isAlive: (pid: number) => boolean = isProcessAlive
): Promise<string[]> {
  const removed: string[] = [];
  const entries = await fs.readdir(tmpDir, { withFileTypes: true }).catch(() => []);
  for (const e of entries) {
    const kind = [PROJECT_SAVE_DIR, PROJECT_OPEN_DIR].find((k) => e.name.startsWith(k));
    const m = kind && e.isDirectory() ? /^(\d+)-/.exec(e.name.slice(kind.length)) : null;
    if (!m || isAlive(Number(m[1]))) continue;
    const ok = await fs.rm(path.join(tmpDir, e.name), { recursive: true, force: true }).then(() => true, () => false);
    if (ok) removed.push(e.name);
  }
  return removed;
}
