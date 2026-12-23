import React, { useState } from 'react';
import {
  Box,
  CircleDot,
  Crosshair,
  Eye,
  Focus,
  SlidersHorizontal,
  SquareDashed,
} from 'lucide-react';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import {
  fitCameraToSelectionOrAll,
  setCameraStandardView,
  toggleCameraProjection,
} from '@ui/actions/workspaceActions';
import { ViewFaceIcon } from '@ui/components/ui';
import { DisplayPopover } from './DisplayPopover';

/**
 * Heavy-Duty Docked Right Viewport View Strip (CloudCompare-style, 54 px wide).
 * Physically bolted to the right edge of the 3D canvas — NEVER floats over the 3D scene
 * and NEVER collides with scale bars, measurements, or the left DB Tree/Properties sidebar.
 */
export const ViewStrip: React.FC = () => {
  const projection = useSceneStore((s) => s.projection);
  const renderSettings = useSceneStore((s) => s.renderSettings);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);

  const showPivotReticle = useUiPrefsStore((s) => s.showPivotReticle);
  const togglePivotReticle = useUiPrefsStore((s) => s.togglePivotReticle);
  const showSelectionBBox = useUiPrefsStore((s) => s.showSelectionBBox);
  const toggleSelectionBBox = useUiPrefsStore((s) => s.toggleSelectionBBox);

  const [displayOpen, setDisplayOpen] = useState(false);

  const cyclePointSize = () => {
    const next = renderSettings.pointSize >= 5 ? 1 : renderSettings.pointSize + 1;
    updateRenderSettings({ pointSize: next });
  };

  return (
    <aside className="vp-view-strip" aria-label="3D Viewport Camera & Display Strip">
      {/* Standard orthographic / isometric camera presets */}
      <button type="button" className="vs-btn vs-code" title="Isometric View (1)" onClick={() => setCameraStandardView('iso')}>
        <ViewFaceIcon face="iso" />
        <span className="vs-micro">Iso</span>
      </button>
      <button type="button" className="vs-btn vs-code" title="Top View +Z (2)" onClick={() => setCameraStandardView('top')}>
        <ViewFaceIcon face="top" />
        <span className="vs-micro">Top</span>
      </button>
      <button type="button" className="vs-btn vs-code" title="Front View -Y (3)" onClick={() => setCameraStandardView('front')}>
        <ViewFaceIcon face="front" />
        <span className="vs-micro">Front</span>
      </button>
      <button type="button" className="vs-btn vs-code" title="Right View +X (4)" onClick={() => setCameraStandardView('right')}>
        <ViewFaceIcon face="right" />
        <span className="vs-micro">Right</span>
      </button>
      <button type="button" className="vs-btn vs-code" title="Left View -X (5)" onClick={() => setCameraStandardView('left')}>
        <ViewFaceIcon face="left" />
        <span className="vs-micro">Left</span>
      </button>
      <button type="button" className="vs-btn vs-code" title="Back View +Y (6)" onClick={() => setCameraStandardView('back')}>
        <ViewFaceIcon face="back" />
        <span className="vs-micro">Back</span>
      </button>

      <div className="vs-sep" />

      {/* Fit & Projection */}
      <button type="button" className="vs-btn" title="Fit Camera to Selection or Scene (F)" aria-label="Fit Camera" onClick={fitCameraToSelectionOrAll}>
        <Focus size={13} />
        <span className="vs-micro">Fit</span>
      </button>
      <button
        type="button"
        className={`vs-btn vs-code${projection === 'orthographic' ? ' active' : ''}`}
        aria-pressed={projection === 'orthographic'}
        title="Toggle Perspective / Orthographic Projection (P)"
        onClick={toggleCameraProjection}
      >
        <Box size={13} />
        <span className="vs-micro">{projection === 'perspective' ? 'Persp' : 'Ortho'}</span>
      </button>

      <div className="vs-sep" />

      {/* Direct Shading & Viewport Toggles */}
      <button
        type="button"
        className={`vs-btn vs-code${renderSettings.edlEnabled ? ' active' : ''}`}
        aria-pressed={renderSettings.edlEnabled}
        title={renderSettings.edlEnabled ? 'Eye-Dome Lighting (EDL): ON — Click to disable' : 'Eye-Dome Lighting (EDL): OFF — Click to enable'}
        onClick={() => updateRenderSettings({ edlEnabled: !renderSettings.edlEnabled })}
      >
        <Eye size={12} />
        <span className="vs-micro">EDL</span>
      </button>
      <button
        type="button"
        className="vs-btn vs-code"
        title={`Point Size: ${renderSettings.pointSize} px — Click to cycle 1..5 px`}
        onClick={cyclePointSize}
      >
        <CircleDot size={13} />
        <span className="vs-micro">{renderSettings.pointSize} px</span>
      </button>
      <button
        type="button"
        className={`vs-btn${showSelectionBBox ? ' active' : ''}`}
        aria-pressed={showSelectionBBox}
        title={showSelectionBBox ? 'Selection Bounding Box: ON — Click to hide' : 'Selection Bounding Box: OFF — Click to show'}
        aria-label="Toggle Selection Bounding Box"
        onClick={toggleSelectionBBox}
      >
        <SquareDashed size={13} />
        <span className="vs-micro">Box</span>
      </button>
      <button
        type="button"
        className={`vs-btn${showPivotReticle ? ' active' : ''}`}
        aria-pressed={showPivotReticle}
        title={showPivotReticle ? '3D Orbit Pivot Reticle: ON' : '3D Orbit Pivot Reticle: OFF'}
        aria-label="Toggle 3D Pivot Reticle"
        onClick={togglePivotReticle}
      >
        <Crosshair size={12} />
        <span className="vs-micro">Pivot</span>
      </button>

      <div className="vs-disp-wrap">
        <button
          type="button"
          className={`vs-btn vp-strip-disp-trigger${displayOpen ? ' active' : ''}`}
          title="Viewport Display, Rasterizer & Sky Background"
          aria-expanded={displayOpen}
          onClick={() => setDisplayOpen((o) => !o)}
        >
          <SlidersHorizontal size={13} />
          <span className="vs-micro">View</span>
        </button>
        {displayOpen && <DisplayPopover onClose={() => setDisplayOpen(false)} />}
      </div>
    </aside>
  );
};
