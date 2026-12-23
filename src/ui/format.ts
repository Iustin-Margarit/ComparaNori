/** 11.8: small text helpers shared by the job list, the progress card and notifications. */

/** "85 ms", "2.4 s", "1 min 5 s". */
export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '—';
  if (ms < 1000) return `${Math.max(1, Math.round(ms))} ms`;
  const s = ms / 1000;
  if (s < 59.95) return `${s.toFixed(1)} s`;
  const total = Math.round(s);
  const min = Math.floor(total / 60);
  return `${min} min${total % 60 ? ` ${total % 60} s` : ''}`;
}

/** Engine stage labels in everyday words, for the progress card. The Jobs list keeps the original. */
export function plainStage(stage: string): string {
  const s = stage.trim().replace(/(\.\.\.|…)$/, '');
  if (/^\w+ \d+\/\d+: /.test(s)) return s; // "Loading 2/5: name"
  if (/cancel/i.test(s)) return 'Cancelling';
  if (/streaming into|^ingest/i.test(s)) return 'Converting a very large file';
  if (/octree|morton|index|display tiles|LOD hierarchy|intensity statistics/i.test(s)) return 'Preparing the 3D view';
  if (/^(decod|decompress|reading|scanning|loading|parsing|opening)|^\S+ loaded$/i.test(s)) return 'Reading the file';
  if (/kd-tree|bvh/i.test(s)) return 'Organising the points';
  if (/^writing /i.test(s) && !/\.\w+$/.test(s)) return 'Writing the file';
  return s.replace(/\s*\((?:[^)]*(?:C\+\+|AVX|SIMD|parallel|mmap)[^)]*)\)/gi, '');
}

/** "Failed to open a.las: [cancelled] ..." → "Opening a.las was cancelled". */
export function describeCancel(message: string): string {
  let m = /^Failed to open (.+?): /.exec(message);
  if (m) return `Opening ${m[1]} was cancelled`;
  m = /^(.+?) failed: /.exec(message);
  return m ? `${m[1]} was cancelled` : 'Cancelled';
}
