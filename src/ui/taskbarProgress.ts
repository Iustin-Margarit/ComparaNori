import { useJobStore, type BackgroundJob } from '@ui/stores/jobStore';

/** A job this long is worth calling the user back for when it ends in the background. */
export const ATTENTION_AFTER_MS = 5000;
const SHOW_AFTER_MS = 1000;

const isActive = (j: BackgroundJob): boolean => j.status === 'running' || j.status === 'cancelling';

/** What the taskbar button shows at `now`: the newest running job, as in the status bar. */
export function taskbarState(jobs: readonly BackgroundJob[], now: number): number | 'busy' | null {
  const job = jobs.find((j) => isActive(j) && now - j.startedAt >= SHOW_AFTER_MS);
  if (!job) return null;
  return job.indeterminate ? 'busy' : Math.round(job.progress * 100) / 100;
}

/** 11.8: mirrors running jobs onto the Windows taskbar button. Returns a stop function. */
export function installTaskbarProgress(
  send: (progress: number | 'busy' | null, attention: boolean) => void,
  enabled: () => boolean
): () => void {
  let last: number | 'busy' | null = null;
  let timer: ReturnType<typeof setInterval> | null = null;
  const longJobs = new Set<string>();

  const tick = (): void => {
    if (!enabled()) return;
    const now = performance.now();
    const { jobs } = useJobStore.getState();
    for (const j of jobs) if (isActive(j) && now - j.startedAt >= ATTENTION_AFTER_MS) longJobs.add(j.id);
    const next = taskbarState(jobs, now);
    const running = jobs.some(isActive);
    const attention = !running && jobs.some((j) => longJobs.has(j.id) && (j.status === 'done' || j.status === 'error'));
    if (next !== last || attention) send(next, attention);
    last = next;
    if (!running) {
      longJobs.clear();
      if (timer) clearInterval(timer);
      timer = null;
    }
  };
  const unsub = useJobStore.subscribe((s) => {
    if (!timer && s.jobs.some(isActive)) timer = setInterval(tick, 250);
  });
  return () => {
    unsub();
    if (timer) clearInterval(timer);
  };
}
