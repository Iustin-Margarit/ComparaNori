import React, { useEffect, useState } from 'react';
import { useJobStore, type BackgroundJob } from '@ui/stores/jobStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { formatDuration, plainStage } from '@ui/format';

/** Work shorter than this shows no card: a flash is noise, and the result speaks for itself. */
export const JOB_CARD_DELAY_MS = 300;
export const MAX_JOB_CARDS = 3;

const isActive = (j: BackgroundJob): boolean => j.status === 'running' || j.status === 'cancelling';

/** Running jobs that deserve a card at `now`, oldest first. */
export function longRunningJobs(jobs: readonly BackgroundJob[], now: number): BackgroundJob[] {
  return jobs.filter((j) => isActive(j) && now - j.startedAt >= JOB_CARD_DELAY_MS).reverse();
}

/** On the welcome screen the card itself shows the file being opened, so it is not shown twice. */
export function jobCardsFor(jobs: readonly BackgroundJob[], now: number, sceneEmpty: boolean): BackgroundJob[] {
  return longRunningJobs(jobs, now).filter((j) => !(sceneEmpty && j.kind === 'open'));
}

/** "File 2 of 5 · Reading the file · 12 s". */
export function jobCardDetail(job: BackgroundJob, now: number): string {
  const secs = Math.floor((now - job.startedAt) / 1000);
  return [
    job.batch ? `File ${job.batch.index} of ${job.batch.total}` : '',
    job.status === 'cancelling' ? 'Cancelling' : plainStage(job.stage),
    secs >= 2 ? formatDuration(secs * 1000).replace('.0 s', ' s') : '',
  ]
    .filter(Boolean)
    .join(' · ');
}

/** `performance.now()`, refreshed while jobs run so delays and elapsed times stay true. */
export function useJobClock(): number {
  const active = useJobStore((s) => s.jobs.some(isActive));
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    if (!active) return;
    setNow(performance.now());
    const t = window.setInterval(() => setNow(performance.now()), 150);
    return () => window.clearInterval(t);
  }, [active]);
  return now;
}

export const JobProgress: React.FC<{ job: BackgroundJob; now: number }> = ({ job, now }) => {
  const cancelJob = useJobStore((s) => s.cancelJob);
  const pct = Math.round(job.progress * 100);
  const waiting = job.batch ? job.batch.total - job.batch.index : 0;
  return (
    <div className="job-card-body">
      <div className="job-card-head">
        <span className="job-card-title truncate" title={job.label}>
          {job.label}
        </span>
        {!job.indeterminate && <span className="job-card-pct">{pct}%</span>}
      </div>
      <div
        className="job-bar-bg"
        role="progressbar"
        aria-label={job.label}
        aria-valuemin={0}
        aria-valuemax={100}
        {...(job.indeterminate ? {} : { 'aria-valuenow': pct })}
      >
        <div
          className={`job-bar-fill job-fill-${job.status}${job.indeterminate ? ' job-fill-indeterminate' : ''}`}
          style={{ width: job.indeterminate ? '100%' : `${Math.max(2, pct)}%` }}
        />
      </div>
      <div className="job-card-foot">
        <span className="job-card-detail truncate" title={job.stage}>
          {jobCardDetail(job, now)}
        </span>
        {job.status === 'running' && waiting > 0 && (
          <button
            type="button"
            className="mini-btn"
            title={`Stop here and skip the ${waiting} file${waiting === 1 ? '' : 's'} still waiting`}
            onClick={() => {
              job.batch?.cancelRest();
              cancelJob(job.id);
            }}
          >
            Cancel All
          </button>
        )}
        {job.status === 'running' && (
          <button
            type="button"
            className="mini-btn"
            disabled={job.cancellable === false}
            title={job.cancellable === false ? 'This step cannot be interrupted; it ends on its own.' : 'Cancel'}
            onClick={() => cancelJob(job.id)}
          >
            {waiting > 0 ? 'Skip' : 'Cancel'}
          </button>
        )}
      </div>
    </div>
  );
};

/** 11.8: what is running now, stacked with the notifications next to the 3D view. */
export const JobCards: React.FC = () => {
  const jobs = useJobStore((s) => s.jobs);
  const sceneEmpty = useSceneStore((s) => Object.keys(s.entities).length === 0);
  const now = useJobClock();
  const cards = jobCardsFor(jobs, now, sceneEmpty);
  if (cards.length === 0) return null;
  return (
    <>
      {cards.length > MAX_JOB_CARDS && (
        <div className="job-card job-card-more">{cards.length - MAX_JOB_CARDS} more running</div>
      )}
      {cards.slice(0, MAX_JOB_CARDS).map((j) => (
        <div key={j.id} className="job-card">
          <JobProgress job={j} now={now} />
        </div>
      ))}
    </>
  );
};
