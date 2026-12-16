import React from 'react';
import { Eye, EyeOff, Loader2 } from 'lucide-react';
import type { ActiveCloudTargetStatus } from '@ui/stores/activeTarget';
import { useSceneStore } from '@ui/stores/sceneStore';
import { PointCloudIcon, MeshTriangleIcon } from './CadIcons';

export interface WorkbenchHeaderProps {
  targetKind?: 'pointcloud' | 'mesh' | 'none';
  targetEntityId?: string | null;
  targetName?: string | null;
  targetMeta?: string;
  status?: ActiveCloudTargetStatus;
  emptyText?: string;
  rightAction?: React.ReactNode;
}

export const WorkbenchHeader: React.FC<WorkbenchHeaderProps> = ({
  targetKind = 'pointcloud',
  targetEntityId,
  targetName,
  targetMeta,
  status = targetName ? 'ready' : 'none',
  emptyText = 'Select a point cloud in the DB Tree',
  rightAction,
}) => {
  const showEntity = useSceneStore((s) => s.showEntity);
  return (
    <div className={`wb-target-pill${status === 'hidden' ? ' is-warn' : ''}`}>
      <div className="wb-target-left">
        <span className="wb-target-icon">
          {targetKind === 'mesh' ? <MeshTriangleIcon size={13} /> : <PointCloudIcon size={13} />}
        </span>
        {targetName ? (
          <div className="wb-target-copy">
            <span className="wb-target-name truncate" title={targetName}>
              {targetName}
            </span>
            {status === 'hidden' && (
              <span className="wb-status-badge warn" title="Target is hidden — show it to run operators">
                <EyeOff size={10} />
                <span>Hidden</span>
              </span>
            )}
            {status === 'verifying' && (
              <span className="wb-status-badge warn" title="Waiting for background verification">
                <Loader2 size={10} className="spin" />
                <span>Verifying</span>
              </span>
            )}
            {targetMeta && status === 'ready' && (
              <span className="wb-target-meta mono">{targetMeta}</span>
            )}
          </div>
        ) : (
          <span className="wb-target-empty truncate">{emptyText}</span>
        )}
      </div>
      {status === 'hidden' && targetEntityId ? (
        <button
          type="button"
          className="wb-show-btn"
          title={`Show "${targetName ?? 'cloud'}" in the 3D viewport`}
          onClick={() => showEntity(targetEntityId)}
        >
          <Eye size={11} />
          <span>Show</span>
        </button>
      ) : (
        rightAction
      )}
    </div>
  );
};
