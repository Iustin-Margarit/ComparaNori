import React, { useMemo, useState } from 'react';
import { Copy, Trash2, X } from 'lucide-react';
import { useSceneStore, type LogEntry } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { copyWithFeedback } from '@ui/feedback';
import { formatDuration } from '@ui/format';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { SegmentedControl } from '@ui/components/ui';

export interface ConsolePanelProps {
  showCloseButton?: boolean;
}

type LogFilter = 'all' | 'info' | 'warn' | 'error';

export const ConsolePanel: React.FC<ConsolePanelProps> = ({ showCloseButton = false }) => {
  const logs = useSceneStore((s) => s.logs);
  const clearLogs = useSceneStore((s) => s.clearLogs);
  const jobs = useJobStore((s) => s.jobs);
  const cancelJob = useJobStore((s) => s.cancelJob);
  const clearCompleted = useJobStore((s) => s.clearCompleted);

  const tab = useUiPrefsStore((s) => s.consoleActiveTab);
  const setConsoleOpen = useUiPrefsStore((s) => s.setConsoleOpen);

  const [filter, setFilter] = useState<LogFilter>('all');
  const [search, setSearch] = useState('');

  const activeJobCount = jobs.filter((j) => j.status === 'running' || j.status === 'cancelling').length;

  const filteredLogs = useMemo(() => {
    const q = search.trim().toLowerCase();
    return [...logs].reverse().filter((entry: LogEntry) => {
      if (filter === 'info' && entry.level !== 'info' && entry.level !== 'ok') return false;
      if (filter === 'warn' && entry.level !== 'warn') return false;
      if (filter === 'error' && entry.level !== 'error') return false;
      if (q && !entry.message.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [logs, filter, search]);

  const handleCopyLogs = () => {
    const text = filteredLogs
      .slice()
      .reverse()
      .map((l) => `[${l.timestamp}] [${l.level.toUpperCase()}] ${l.message}`)
      .join('\n');
    void copyWithFeedback(text, `${filteredLogs.length} log line${filteredLogs.length === 1 ? '' : 's'}`);
  };

  return (
    <div className="panel-body console-panel">
      <div className="console-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <SegmentedControl
            accentActive
            value={tab}
            options={[
              { value: 'console', label: `Console (${logs.length})` },
              {
                value: 'jobs',
                label: activeJobCount > 0 ? `Jobs (${activeJobCount} active)` : `Jobs (${jobs.length})`,
              },
            ]}
            onChange={(next) => setConsoleOpen(true, next)}
          />

          {tab === 'console' && (
            <>
              <div style={{ display: 'inline-flex', gap: 3 }}>
                {(['all', 'info', 'warn', 'error'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={`mini-btn${filter === f ? ' active' : ''}`}
                    onClick={() => setFilter(f)}
                  >
                    {f[0].toUpperCase() + f.slice(1)}
                  </button>
                ))}
              </div>
              <input
                type="text"
                className="search-input"
                style={{ width: 160, padding: '3px 7px' }}
                placeholder="Filter logs…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </>
          )}
        </div>

        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
          {tab === 'console' ? (
            <>
              <button
                type="button"
                className="mini-btn"
                title="Copy visible logs"
                disabled={filteredLogs.length === 0}
                onClick={handleCopyLogs}
              >
                <Copy size={12} />
                <span>Copy</span>
              </button>
              <button type="button" className="mini-btn" onClick={clearLogs}>
                <Trash2 size={12} />
                <span>Clear</span>
              </button>
            </>
          ) : (
            <button type="button" className="mini-btn" onClick={clearCompleted}>
              <Trash2 size={12} />
              <span>Clear Done</span>
            </button>
          )}
          {showCloseButton && (
            <button
              type="button"
              className="ui-icon-btn"
              style={{ width: 24, height: 24 }}
              title="Close Drawer"
              aria-label="Close Console Drawer"
              onClick={() => setConsoleOpen(false)}
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      {tab === 'console' ? (
        <div className="console-log-list mono">
          {filteredLogs.length === 0 ? (
            <div className="empty-hint">
              {logs.length === 0
                ? 'Console output & 4×4 transformation logs appear here.'
                : 'No log entries match the active filter.'}
            </div>
          ) : (
            filteredLogs.map((entry) => (
              <div key={entry.id} className={`log-line log-${entry.level}`}>
                <span className="log-time">[{entry.timestamp}]</span>
                <span className="log-msg">{entry.message}</span>
              </div>
            ))
          )}
        </div>
      ) : (
        <div className="jobs-list">
          {jobs.length === 0 ? (
            <div className="empty-hint">Nothing has run yet. Loads, saves and tools you run are listed here.</div>
          ) : (
            jobs.map((job) => (
              <div key={job.id} className={`job-row job-${job.status}`}>
                <div className="job-top">
                  <strong>{job.label}</strong>
                  <span className="mono">
                    {job.status === 'running' || job.status === 'cancelling'
                      ? job.indeterminate
                        ? '…'
                        : `${Math.round(job.progress * 100)}%`
                      : job.elapsedMs !== undefined
                        ? formatDuration(job.elapsedMs)
                        : job.status}
                  </span>
                </div>
                <div className="job-sub">
                  <span>{job.stage}</span>
                  {job.status === 'running' && (
                    <button
                      type="button"
                      className="mini-btn danger"
                      onClick={() => cancelJob(job.id)}
                      disabled={job.cancellable === false}
                      title={
                        job.cancellable === false
                          ? 'This step cannot be interrupted; it will finish on its own.'
                          : 'Cancel this job'
                      }
                    >
                      Cancel
                    </button>
                  )}
                </div>
                <div className="job-bar-bg">
                  <div
                    className={`job-bar-fill job-fill-${job.status}${
                      job.indeterminate && (job.status === 'running' || job.status === 'cancelling')
                        ? ' job-fill-indeterminate'
                        : ''
                    }`}
                    style={{
                      width: job.indeterminate
                        ? job.status === 'running' || job.status === 'cancelling'
                          ? '100%'
                          : `${Math.round(job.progress * 100)}%`
                        : `${Math.max(4, Math.round(job.progress * 100))}%`,
                    }}
                  />
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
};
