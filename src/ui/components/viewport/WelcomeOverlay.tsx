import React, { useEffect, useState } from 'react';
import { FolderOpen, GraduationCap, Mountain } from 'lucide-react';
import { APP_NAME } from '@shared/appIdentity';
import type { RecentFileEntry } from '@shared/ipc';
import {
  generateSyntheticAction,
  openFilesAction,
  openRecentFileAction,
} from '@ui/actions/workspaceActions';
import { ComparaNoriMark, JobProgress, longRunningJobs, useJobClock } from '@ui/components/ui';
import { useJobStore } from '@ui/stores/jobStore';
import { startTutorial } from '@ui/stores/tutorialStore';

/** Pure visibility predicate (never shown in smoke/bench mode or when entities are loaded). */
export function shouldShowWelcomeOverlay(entityCount: number, isSmokeMode: boolean): boolean {
  return entityCount === 0 && !isSmokeMode;
}

const SUPPORTED_FORMATS = 'LAS/LAZ, E57, PLY, PTX, PCD, XYZ/CSV/TXT, OBJ/STL/GLB, DXF/SHP and .CNORI';

/** The folder a file is in, without the way to it (the row's tooltip has the whole path). */
export function folderName(filePath: string): string {
  return filePath.split(/[\\/]/).slice(-2, -1)[0] ?? '';
}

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
        if (active) setRecentFiles(list.slice(0, 4));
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
          <ComparaNoriMark size={34} />
          <div className="vp-welcome-title">{APP_NAME}</div>
        </div>

        {loading.length > 0 ? (
          <div className="vp-welcome-loading" role="status">
            {loading.map((j) => (
              <JobProgress key={j.id} job={j} now={now} />
            ))}
          </div>
        ) : (
          <>
            <div className="vp-welcome-open">
              <button type="button" className="ui-btn primary vp-welcome-main" onClick={() => void openFilesAction()}>
                <FolderOpen size={15} />
                <span>Open File…</span>
              </button>
              <p title={SUPPORTED_FORMATS}>or drop a scan, a mesh or a map drawing here</p>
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
                    <span className="vp-recent-name">{rf.name}</span>
                    <span className="vp-recent-folder">{folderName(rf.path)}</span>
                  </button>
                ))}
              </div>
            )}

            <div className="vp-welcome-foot">
              <button
                type="button"
                className="ui-btn ghost sm"
                title="A made-up terrain with 1 million points. More samples: File → Sample data"
                onClick={() => void generateSyntheticAction(1_000_000)}
              >
                <Mountain size={14} />
                <span>Open a Sample</span>
              </button>
              <button type="button" className="ui-btn ghost sm" title="The first steps, in five short cards" onClick={startTutorial}>
                <GraduationCap size={14} />
                <span>Tutorial</span>
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
