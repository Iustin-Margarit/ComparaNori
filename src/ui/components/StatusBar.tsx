import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  LayoutGrid,
  Terminal,
  X,
} from 'lucide-react';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { formatTelemetryStatus } from '@ui/components/viewport/telemetryFormat';
import { requestViewportRemount } from '@ui/actions/workspaceActions';
import { SegmentedControl } from '@ui/components/ui';

export interface StatusBarProps {
  onResetLayout: () => void;
}

function fmtCompactCount(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function fmtBytes(bytes: number): string {
  if (bytes <= 0) return '0 MB';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

function shortGpuName(desc: string | undefined): string {
  if (!desc) return 'GPU';
  const cleaned = desc
    .replace(/ANGLE\s*\([^,]+,\s*/i, '')
    .replace(/\s*\(0x[0-9a-f]+\)/gi, '')
    .replace(/Direct3D11.*$/i, '')
    .trim();
  return cleaned.length > 22 ? `${cleaned.slice(0, 21)}…` : cleaned;
}

export const StatusBar: React.FC<StatusBarProps> = ({ onResetLayout }) => {
  const logs = useSceneStore((s) => s.logs);
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const sysInfo = useSceneStore((s) => s.sysInfo);
  const gpuInfo = useSceneStore((s) => s.gpuInfo);
  const stats = useSceneStore((s) => s.stats);
  const preferredBackend = useSceneStore((s) => s.preferredBackend);
  const setPreferredBackend = useSceneStore((s) => s.setPreferredBackend);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);

  const jobs = useJobStore((s) => s.jobs);
  const cancelJob = useJobStore((s) => s.cancelJob);

  const consoleOpen = useUiPrefsStore((s) => s.consoleOpen);
  const toggleConsoleOpen = useUiPrefsStore((s) => s.toggleConsoleOpen);
  const setConsoleOpen = useUiPrefsStore((s) => s.setConsoleOpen);
  const viewportIdle = useUiPrefsStore((s) => s.viewportIdle);

  const [hwOpen, setHwOpen] = useState(false);
  const hwRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!hwOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (hwRef.current && !hwRef.current.contains(e.target as Node)) {
        setHwOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setHwOpen(false);
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [hwOpen]);

  const errorCount = logs.filter((l) => l.level === 'error').length;
  const warnCount = logs.filter((l) => l.level === 'warn').length;
  const latestLog = logs.length > 0 ? logs[logs.length - 1] : null;

  const activeJobs = jobs.filter((j) => j.status === 'running' || j.status === 'cancelling');
  const activeJob = activeJobs[0] ?? null;

  const firstSelected = selectedIds.length === 1 ? entities[selectedIds[0]] : null;
  const hasGlobalShift =
    firstSelected?.kind === 'pointcloud' &&
    firstSelected.cloudSummary &&
    firstSelected.cloudSummary.globalShift.some((v) => Math.abs(v) > 1e-6);

  const backendLabel = gpuInfo ? gpuInfo.backend.toUpperCase() : 'INIT';
  const simdLabel = sysInfo ? sysInfo.simdLevel.split(' ')[0] : 'CPU';

  const vramUsed = stats?.vramUsedBytes ?? 0;
  const vramBudget = stats?.vramBudgetBytes ?? 1;
  const vramPct = Math.min(100, Math.round((vramUsed / Math.max(1, vramBudget)) * 100));

  return (
    <footer className="statusbar">
      <div className="statusbar-left">
        <button
          type="button"
          className={`statusbar-btn${consoleOpen ? ' active' : ''}`}
          title={consoleOpen ? 'Collapse Console & Jobs Drawer' : 'Expand Console & Jobs Drawer'}
          onClick={toggleConsoleOpen}
        >
          {consoleOpen ? <ChevronDown size={12} /> : <ChevronUp size={12} />}
          <Terminal size={12} />
          <span>Console</span>
          <span
            className={`statusbar-badge${errorCount > 0 ? ' has-error' : warnCount > 0 ? ' has-warn' : ''}`}
          >
            {errorCount > 0 ? `${errorCount} err` : warnCount > 0 ? `${warnCount} warn` : logs.length}
          </span>
        </button>

        {latestLog && (
          <span
            className={`truncate mono log-${latestLog.level}`}
            style={{ fontSize: 'var(--text-xs)', opacity: 0.85, cursor: 'pointer' }}
            title={latestLog.message}
            onClick={() => setConsoleOpen(true, 'console')}
          >
            {latestLog.message}
          </span>
        )}
      </div>

      <div className="statusbar-center">
        {activeJob ? (
          <div className="statusbar-job-pill" title={`${activeJob.label}: ${activeJob.stage}`}>
            <span className="truncate" style={{ fontSize: 'var(--text-sm)', fontWeight: 500 }}>
              {activeJob.label}
              {activeJob.stage ? ` · ${activeJob.stage}` : ''}
            </span>
            <div className="statusbar-job-bar">
              <div
                className={`statusbar-job-fill${activeJob.indeterminate ? ' job-fill-indeterminate' : ''}`}
                style={{
                  width: activeJob.indeterminate
                    ? '100%'
                    : `${Math.max(4, Math.round(activeJob.progress * 100))}%`,
                }}
              />
            </div>
            <span className="mono" style={{ fontSize: 'var(--text-xs)' }}>
              {activeJob.indeterminate ? '…' : `${Math.round(activeJob.progress * 100)}%`}
            </span>
            {activeJob.status === 'running' && (
              <button
                type="button"
                className="statusbar-job-cancel"
                disabled={activeJob.cancellable === false}
                title={
                  activeJob.cancellable === false
                    ? 'Current step cannot be interrupted'
                    : 'Cancel running job'
                }
                onClick={() => cancelJob(activeJob.id)}
              >
                Cancel
              </button>
            )}
            {activeJobs.length > 1 && (
              <button
                type="button"
                className="statusbar-btn"
                onClick={() => setConsoleOpen(true, 'jobs')}
              >
                +{activeJobs.length - 1}
              </button>
            )}
          </div>
        ) : firstSelected ? (
          <div className="truncate" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span style={{ color: 'var(--text-primary)', fontWeight: 500 }}>{firstSelected.name}</span>
            {firstSelected.kind === 'pointcloud' && (
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 'var(--text-xs)' }}>
                {fmtCompactCount(
                  firstSelected.cloudSummary?.pointCount ?? firstSelected.octreeMeta?.totalPoints ?? 0
                )}{' '}
                pts
              </span>
            )}
            {firstSelected.kind === 'mesh' && firstSelected.meshSummary && (
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 'var(--text-xs)' }}>
                {fmtCompactCount(firstSelected.meshSummary.triangleCount)} tris
              </span>
            )}
            {firstSelected.kind === 'polylines' && firstSelected.vectorData && (
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 'var(--text-xs)' }}>
                {fmtCompactCount(firstSelected.vectorData.polylineCount)} lines
              </span>
            )}
            {hasGlobalShift && <span className="statusbar-badge">Global Shift</span>}
          </div>
        ) : selectedIds.length > 1 ? (
          <span className="mono" style={{ fontSize: 'var(--text-xs)' }}>
            {selectedIds.length} entities selected
          </span>
        ) : (
          <span style={{ color: 'var(--text-muted)', fontSize: 'var(--text-sm)' }}>No selection</span>
        )}
      </div>

      <div className="statusbar-right" ref={hwRef}>
        {stats && (() => {
          const telem = formatTelemetryStatus(stats, viewportIdle);
          return (
            <span className="statusbar-telem" title="Live Viewport Telemetry">
              <span className={`vp-fps-dot${telem.state !== 'ok' ? ` ${telem.state}` : ''}`} />
              <span>{telem.label}</span>
              <span className="vp-telemetry-sep">|</span>
              <span>{fmtCompactCount(stats.renderedPoints)}/{fmtCompactCount(stats.totalPoints)} pts</span>
            </span>
          );
        })()}
        <button
          type="button"
          className="statusbar-hw-pill"
          title="System, GPU & Memory Info"
          onClick={() => setHwOpen((o) => !o)}
        >
          <Cpu size={11} />
          <span>
            {shortGpuName(gpuInfo?.description)} · {backendLabel} · {simdLabel}
          </span>
        </button>

        <button
          type="button"
          className="statusbar-btn"
          title="Reset Workspace Layout"
          aria-label="Reset Workspace Layout"
          onClick={onResetLayout}
        >
          <LayoutGrid size={12} />
        </button>

        {hwOpen && (
          <div className="statusbar-hw-popover fui-reticle">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: 'var(--text-base)', color: 'var(--text-primary)' }}>System &amp; GPU</strong>
              <button
                type="button"
                className="ui-toast-close"
                aria-label="Close System Info"
                onClick={() => setHwOpen(false)}
              >
                <X size={13} />
              </button>
            </div>

            <div className="kv-grid">
              <span className="kv-key">GPU</span>
              <span className="kv-val mono truncate" title={gpuInfo?.description}>
                {gpuInfo?.description ?? 'Detecting…'}
              </span>
              <span className="kv-key">Backend</span>
              <span className="kv-val mono">
                {stats ? stats.rasterizerMode.toUpperCase() : backendLabel}
              </span>
              <span className="kv-key">CPU / SIMD</span>
              <span className="kv-val mono">
                {sysInfo ? `${sysInfo.logicalCores}T · ${sysInfo.simdLevel}` : 'Loading…'}
              </span>
              <span className="kv-key">Host RAM</span>
              <span className="kv-val mono">
                {sysInfo ? fmtBytes(sysInfo.totalRamBytes) : '—'}
              </span>
              <span className="kv-key">Tile VRAM</span>
              <span className="kv-val mono">
                {fmtBytes(vramUsed)} / {fmtBytes(vramBudget)} ({vramPct}%)
              </span>
            </div>

            <div className="job-bar-bg">
              <div
                className="job-bar-fill job-fill-running"
                style={{ width: `${Math.max(2, vramPct)}%` }}
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <span style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>Renderer Backend</span>
              <SegmentedControl
                fullWidth
                accentActive
                value={preferredBackend === 'webgl2' ? 'webgl2' : 'webgpu'}
                options={[
                  { value: 'webgpu', label: 'WebGPU' },
                  { value: 'webgl2', label: 'WebGL 2' },
                ]}
                onChange={(next) => {
                  setPreferredBackend(next);
                  updateRenderSettings({
                    rasterizerMode: next === 'webgl2' ? 'webgl2' : 'webgpu-hqs',
                  });
                  requestViewportRemount();
                }}
              />
            </div>
          </div>
        )}
      </div>
    </footer>
  );
};
