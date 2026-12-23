import React, { useEffect, useState } from 'react';
import { Clock, FolderOpen, Upload } from 'lucide-react';
import { APP_NAME } from '@shared/appIdentity';
import type { RecentFileEntry } from '@shared/ipc';
import {
  createDemoMeshAction,
  generateSyntheticAction,
  openFilesAction,
  openRecentFileAction,
} from '@ui/actions/workspaceActions';
import { ComparaNoriMark, JobProgress, longRunningJobs, useJobClock } from '@ui/components/ui';
import { useJobStore } from '@ui/stores/jobStore';

/** Pure visibility predicate (never shown in smoke/bench mode or when entities are loaded). */
export function shouldShowWelcomeOverlay(entityCount: number, isSmokeMode: boolean): boolean {
  return entityCount === 0 && !isSmokeMode;
}

const SUPPORTED_FORMATS = ['LAS/LAZ', 'E57', 'PLY', 'PTX', 'PCD', 'XYZ/CSV/TXT', 'OBJ/STL/GLB', '.CNORI', 'DXF/SHP'];

export const WelcomeOverlay: React.FC = () => {
  const [recentFiles, setRecentFiles] = useState<RecentFileEntry[]>([]);
  // 11.8: while the first file loads, this card shows its progress instead of "Ready".
  const jobs = useJobStore((s) => s.jobs);
  const now = useJobClock();
  const loading = longRunningJobs(jobs, now).filter((j) => j.kind === 'open');
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let active = true;
    void window.cnori
      .getRecentFiles()
      .then((list) => {
        if (active) setRecentFiles(list.slice(0, 5));
      })
      .catch(() => {
        if (active) setRecentFiles([]);
      });
    return () => {
      active = false;
    };
  }, [refresh]);

  return (
    <div
      className="vp-welcome-wrap"
      onMouseDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      <div className="vp-welcome-card vp-hud fui-reticle">
        <div className="vp-welcome-head">
          <ComparaNoriMark size={30} />
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="vp-welcome-title">{APP_NAME}</div>
            <div className="vp-welcome-sub">High-Performance 3D Point Cloud &amp; Mesh Studio</div>
          </div>
          <span className="vp-welcome-status-tag" role="status">
            {loading.length > 0 ? 'Loading…' : 'Ready'}
          </span>
        </div>

        {loading.length > 0 ? (
          <div className="vp-welcome-loading">
            {loading.map((j) => (
              <JobProgress key={j.id} job={j} now={now} />
            ))}
          </div>
        ) : (
          <>

        <div className="vp-welcome-dropzone">
          <Upload size={20} style={{ color: 'var(--accent)' }} />
          <div className="vp-welcome-drop-title">
            Drop point clouds, meshes, or GIS contours here to open
          </div>
          <button
            type="button"
            className="ui-btn primary"
            onClick={() => void openFilesAction()}
          >
            <FolderOpen size={13} />
            <span>Open File…</span>
            <span className="ui-kbd" style={{ background: 'rgba(0,0,0,0.18)', color: 'inherit', borderColor: 'transparent' }}>
              Ctrl+O
            </span>
          </button>
          <div className="vp-format-pills">
            {SUPPORTED_FORMATS.map((fmt) => (
              <span key={fmt} className="vp-format-pill">
                {fmt}
              </span>
            ))}
          </div>
        </div>

        {recentFiles.length > 0 && (
          <div className="vp-welcome-recent">
            <div className="vp-welcome-section-label">Recent files</div>
            {recentFiles.map((rf) => (
              <button
                key={rf.path}
                type="button"
                className="vp-recent-row"
                title={rf.path}
                onClick={() => void openRecentFileAction(rf.path).finally(() => setRefresh((n) => n + 1))}
              >
                <Clock size={12} style={{ color: 'var(--accent)', flexShrink: 0 }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div className="truncate" style={{ fontWeight: 600, fontSize: 'var(--text-base)' }}>
                    {rf.name}
                  </div>
                  <div className="vp-recent-path">{rf.path}</div>
                </div>
                <span className="vp-format-pill">{rf.ext.toUpperCase()}</span>
              </button>
            ))}
          </div>
        )}

        <div className="vp-welcome-samples">
          <span className="vp-welcome-section-label">Samples</span>
          <div className="vp-welcome-sample-btns">
            <button
              type="button"
              className="ui-btn sm"
              onClick={() => void generateSyntheticAction(1_000_000)}
            >
              1M Terrain
            </button>
            <button
              type="button"
              className="ui-btn sm"
              onClick={() => void generateSyntheticAction(10_000_000)}
            >
              10M Cloud
            </button>
            <button
              type="button"
              className="ui-btn sm"
              onClick={() => void createDemoMeshAction('icosphere')}
            >
              Demo Mesh
            </button>
          </div>
        </div>
          </>
        )}
      </div>
    </div>
  );
};
