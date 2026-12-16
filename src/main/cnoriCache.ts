/**
 * H-27b3: the engine's streaming-ingest cache folder (`userData/cnori-cache`).
 *
 * The engine names every file it writes there `ingest-<engine pid>-...` (staged temps and spill
 * files add a leading dot) and removes each `.cnori` name as soon as it has opened the file: the
 * mapping keeps the data and the OS frees the space when the cloud is released. A name survives
 * only if an engine died between writing and opening. At startup such files are deleted when the
 * process that wrote them is gone; files of a live process (a second app instance) are kept.
 */
import fs from 'node:fs/promises';
import path from 'node:path';

const OWNED_NAME = /^\.?ingest-(\d+)-/;

/** True while process `pid` exists (EPERM: it exists but belongs to someone else). */
export function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

export interface CacheSweepResult {
  removed: string[];
  kept: string[];
}

/** Creates `dir` and deletes the cache files whose writer process is gone. Never throws on a file. */
export async function prepareCacheDir(
  dir: string,
  isAlive: (pid: number) => boolean = isProcessAlive
): Promise<CacheSweepResult> {
  await fs.mkdir(dir, { recursive: true });
  const out: CacheSweepResult = { removed: [], kept: [] };
  for (const ent of await fs.readdir(dir, { withFileTypes: true })) {
    const m = OWNED_NAME.exec(ent.name);
    if (!m || !ent.isFile()) continue;  // not ours: leave it alone
    const pid = Number(m[1]);
    if (pid > 0 && isAlive(pid)) {
      out.kept.push(ent.name);
      continue;
    }
    try {
      await fs.unlink(path.join(dir, ent.name));
      out.removed.push(ent.name);
    } catch {
      out.kept.push(ent.name);  // still mapped or locked by something; try again next start
    }
  }
  return out;
}
