import { cloudSaveFileName, meshSaveFileName } from '@shared/appIdentity';
import type { BatchExportItemSpec } from '@shared/ipc';

/** What to do about files of the same names already in the chosen folder. */
export type ExistingFilesPolicy = 'keep-both' | 'replace';

export interface BatchExportNames {
  /** One file name per item, in item order; no two are the same (Windows ignores case). */
  names: string[];
  /** Files already in the folder whose name an item wanted (`replace` overwrites these). */
  conflicts: string[];
}

/** `scan.laz` -> `scan_2.laz` */
function numbered(fileName: string, n: number): string {
  const dot = fileName.lastIndexOf('.');
  return `${fileName.slice(0, dot)}_${n}${fileName.slice(dot)}`;
}

/**
 * BL-113: names the files of a batch export into a folder that already holds `existing` files.
 * The folder is often the one the scans came from: exporting `site.laz` next to itself replaced
 * the user's original without a word. `keep-both` numbers a taken name (`site_2.laz`); `replace`
 * reuses it (the caller asked first). Items of the batch never share a name under either policy.
 */
export function planBatchExportNames(
  items: ReadonlyArray<Pick<BatchExportItemSpec, 'name' | 'kind' | 'ext'>>,
  existing: Iterable<string>,
  policy: ExistingFilesPolicy
): BatchExportNames {
  const onDisk = new Map<string, string>();
  for (const f of existing) onDisk.set(f.toLowerCase(), f);
  const used = new Set<string>();
  const conflicts = new Map<string, string>();
  const names = items.map((item) => {
    const plain = item.kind === 'mesh' ? meshSaveFileName(item.name, item.ext) : cloudSaveFileName(item.name, item.ext);
    let candidate = plain;
    for (let n = 2; ; n++) {
      const key = candidate.toLowerCase();
      if (!used.has(key)) {
        const taken = onDisk.get(key);
        if (taken === undefined) break;
        conflicts.set(key, taken);
        if (policy === 'replace') break;
      }
      candidate = numbered(plain, n);
    }
    used.add(candidate.toLowerCase());
    return candidate;
  });
  return { names, conflicts: [...conflicts.values()] };
}
