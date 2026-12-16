import React from 'react';
import { BarChart3, X } from 'lucide-react';
import type { ColorRampId } from '@shared/ipc';
import { focusDockPanel } from '@ui/dockApi';

export interface ScalarRampHudProps {
  title: string;
  ramp: ColorRampId;
  minVal: number;
  maxVal: number;
  onClose?: () => void;
}

function fmtTick(v: number): string {
  if (!Number.isFinite(v)) return '0';
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

export const ScalarRampHud: React.FC<ScalarRampHudProps> = ({
  title,
  ramp,
  minVal,
  maxVal,
  onClose,
}) => {
  const midVal = 0.5 * (minVal + maxVal);

  return (
    <div
      className="vp-hud vp-scalar-hud fui-reticle"
      onMouseDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 3, width: '100%', justifyContent: 'center' }}>
        <div className="vp-scalar-title" title={title}>
          {title}
        </div>
        {onClose && (
          <button
            type="button"
            className="tree-search-clear"
            style={{ position: 'static', padding: 1 }}
            title="Hide Color Legend (re-enable in View popover)"
            aria-label="Hide Color Legend"
            onClick={onClose}
          >
            <X size={10} />
          </button>
        )}
      </div>
      <div className="vp-scalar-tick">{fmtTick(maxVal)}</div>
      <div className={`vp-scalar-bar ramp-${ramp}`} />
      <div className="vp-scalar-tick mid">{fmtTick(midVal)}</div>
      <div className="vp-scalar-tick">{fmtTick(minVal)}</div>
      <button
        type="button"
        className="vp-scalar-hist-btn"
        title="Open Scalar Histogram & Range Filter"
        onClick={() => focusDockPanel('scalarHistogram')}
      >
        <BarChart3 size={10} />
        <span>Hist</span>
      </button>
    </div>
  );
};
