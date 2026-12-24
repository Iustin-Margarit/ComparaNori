import { create } from 'zustand';
import { isCancelledError, type JobEvent } from '@shared/engineProtocol';

export type JobStatus = 'running' | 'cancelling' | 'done' | 'error' | 'cancelled';

export interface BackgroundJob {
  id: string;
  label: string;
  stage: string;
  progress: number; // 0..1, meaningful only when !indeterminate
  /** True until the native engine reports real progress (H-03: no fake percentages). */
  indeterminate: boolean;
  /** undefined = not known yet; false = the running native call has no cancellation token. */
  cancellable?: boolean;
  status: JobStatus;
  startedAt: number;
  elapsedMs?: number;
  error?: string;
  /** Optional extra cancel hook for UI-side work (e.g. GPU snapshot). Native jobs cancel via the bridge. */
  cancelFn?: () => void;
  /** 11.8: 'open' jobs bring something into the scene; the welcome card shows them. */
  kind?: 'open';
  /** 11.8: place in a multi-file open, and how to skip the files still waiting. */
  batch?: { index: number; total: number; cancelRest: () => void };
  /** 8.1: the pipeline step this job is at. */
  step?: { index: number; total: number };
}

export type JobOptions = Pick<BackgroundJob, 'kind' | 'batch'>;

interface JobState {
  jobs: BackgroundJob[];
  startJob: (label: string, stage?: string, cancelFn?: () => void, opts?: JobOptions) => string;
  /** Stage label and/or real progress. Supplying `progress` clears the indeterminate state. */
  updateJob: (id: string, patch: Partial<Pick<BackgroundJob, 'stage' | 'progress' | 'step'>>) => void;
  /** Applies a native engine job event (wired once in App via window.cnori.onJobEvent). */
  applyJobEvent: (id: string, ev: JobEvent) => void;
  finishJob: (id: string, elapsedMs?: number) => void;
  failJob: (id: string, error: string) => void;
  /** Requests cancellation; the job becomes 'cancelled' once the engine rejects the call. */
  cancelJob: (id: string) => void;
  clearCompleted: () => void;
}

type NativeCanceller = (jobId: string) => Promise<boolean>;
let nativeCanceller: NativeCanceller | null = null;

/** Wires native cancellation (window.cnori.cancelJob) into the store. Kept injectable for tests. */
export function configureJobBridge(opts: { cancel: NativeCanceller | null }): void {
  nativeCanceller = opts.cancel;
}

let nextJobSeq = 1;

const isActive = (j: BackgroundJob) => j.status === 'running' || j.status === 'cancelling';

export const useJobStore = create<JobState>((set, get) => {
  const patchJob = (id: string, fn: (j: BackgroundJob) => BackgroundJob) =>
    set((s) => ({ jobs: s.jobs.map((j) => (j.id === id ? fn(j) : j)) }));

  return {
    jobs: [],

    startJob: (label, stage = 'Starting...', cancelFn, opts) => {
      const id = `job-${nextJobSeq++}`;
      const entry: BackgroundJob = {
        id,
        label,
        stage,
        progress: 0,
        indeterminate: true,
        status: 'running',
        startedAt: performance.now(),
        cancelFn,
        ...opts,
      };
      set((s) => ({ jobs: [entry, ...s.jobs].slice(0, 40) }));
      return id;
    },

    updateJob: (id, patch) =>
      patchJob(id, (j) =>
        !isActive(j)
          ? j
          : {
              ...j,
              ...(patch.step !== undefined ? { step: patch.step } : {}),
              ...(patch.stage !== undefined && j.status === 'running' ? { stage: patch.stage } : {}),
              ...(patch.progress !== undefined
                ? { progress: Math.min(1, Math.max(0, patch.progress)), indeterminate: false }
                : {}),
            }
      ),

    applyJobEvent: (id, ev) =>
      patchJob(id, (j) => {
        if (!isActive(j)) return j;
        if (ev.type === 'started') {
          // A UI job may span several native calls; it is cancellable if the current one is.
          return { ...j, cancellable: ev.cancellable };
        }
        return {
          ...j,
          progress: Math.min(1, Math.max(j.indeterminate ? 0 : j.progress, ev.progress)),
          indeterminate: false,
          stage: j.status === 'running' && ev.stage ? ev.stage : j.stage,
        };
      }),

    finishJob: (id, elapsedMs) =>
      patchJob(id, (j) =>
        !isActive(j)
          ? j
          : {
              ...j,
              status: 'done',
              progress: 1,
              indeterminate: false,
              stage: 'Completed',
              elapsedMs: elapsedMs ?? performance.now() - j.startedAt,
            }
      ),

    failJob: (id, error) =>
      patchJob(id, (j) => {
        if (!isActive(j)) return j;
        const cancelled = j.status === 'cancelling' || isCancelledError(error);
        return {
          ...j,
          status: cancelled ? 'cancelled' : 'error',
          stage: cancelled ? 'Cancelled' : error,
          error: cancelled ? undefined : error,
          elapsedMs: performance.now() - j.startedAt,
        };
      }),

    cancelJob: (id) => {
      const job = get().jobs.find((j) => j.id === id);
      if (!job || job.status !== 'running') return;
      job.cancelFn?.();
      patchJob(id, (j) => ({ ...j, status: 'cancelling', stage: 'Cancelling...' }));
      if (nativeCanceller) {
        void nativeCanceller(id).catch(() => {
          /* engine unavailable: the pending call will be rejected by the engine client */
        });
      }
    },

    clearCompleted: () =>
      set((s) => ({
        jobs: s.jobs.filter(isActive),
      })),
  };
});
