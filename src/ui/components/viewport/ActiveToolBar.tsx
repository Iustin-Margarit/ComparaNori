import { currentUnit } from '@shared/units';
import React from 'react';
import {
  Activity,
  ArrowLeftRight,
  Box,
  Check,
  Columns2,
  Crop,
  Crosshair,
  DraftingCompass,
  Eraser,
  Focus,
  Globe,
  Highlighter,
  Lasso,
  Layers,
  Magnet,
  Maximize2,
  Move,
  Paintbrush,
  Pentagon,
  RotateCw,
  Ruler,
  Scissors,
  SlidersHorizontal,
  SquareDashed,
  Trash2,
  TrendingUp,
  X,
} from 'lucide-react';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  computeElevationProfileAction,
  executeSegmentationAction,
  extractClipBoxAction,
  fitClipBoxToSelectionAction,
} from '@ui/actions/workspaceActions';
import { openToolsTab } from '@ui/dockApi';
import {
  ClipBoxIcon,
  NumberScrubber,
  ScissorsLassoIcon,
  SegmentedControl,
  TransformGizmoIcon,
} from '@ui/components/ui';

export const ActiveToolBar: React.FC = () => {
  const unit = useSceneStore((s) => s.lengthUnit);
  const activeTool = useToolStore((s) => s.activeTool);
  const setActiveTool = useToolStore((s) => s.setActiveTool);
  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const setClipBoxEnabled = useToolStore((s) => s.setClipBoxEnabled);
  const clipBox = useToolStore((s) => s.clipBox);
  const updateClipBox = useToolStore((s) => s.updateClipBox);

  const segPolyNdc = useToolStore((s) => s.segPolyNdc);
  const segPolyClosed = useToolStore((s) => s.segPolyClosed);
  const segPreviewHighlight = useToolStore((s) => s.segPreviewHighlight);
  const setSegPreviewHighlight = useToolStore((s) => s.setSegPreviewHighlight);
  const clearSegSelection = useToolStore((s) => s.clearSegSelection);

  const brushRadius = useToolStore((s) => s.brushRadius);
  const setBrushRadius = useToolStore((s) => s.setBrushRadius);
  const brushEraseMode = useToolStore((s) => s.brushEraseMode);
  const setBrushEraseMode = useToolStore((s) => s.setBrushEraseMode);
  const brushStrokes = useToolStore((s) => s.brushStrokes);

  const gizmoMode = useToolStore((s) => s.gizmoMode);
  const setGizmoMode = useToolStore((s) => s.setGizmoMode);
  const gizmoSpace = useToolStore((s) => s.gizmoSpace);
  const setGizmoSpace = useToolStore((s) => s.setGizmoSpace);
  const gizmoSnapEnabled = useToolStore((s) => s.gizmoSnapEnabled);
  const setGizmoSnapEnabled = useToolStore((s) => s.setGizmoSnapEnabled);

  const lastPickHit = useToolStore((s) => s.lastPickHit);
  const measurePoints = useToolStore((s) => s.measurePoints);
  const clearMeasurePoints = useToolStore((s) => s.clearMeasurePoints);

  if (activeTool === 'navigate' && !clipBoxEnabled) return null;

  const isPolySeg =
    activeTool === 'segment-polygon' ||
    activeTool === 'segment-rect' ||
    activeTool === 'segment-lasso';

  let measureSummary = 'Click cloud points to measure';
  if (activeTool === 'pick-inspect' && lastPickHit) {
    measureSummary = `X ${lastPickHit.globalXyz[0].toFixed(3)} · Y ${lastPickHit.globalXyz[1].toFixed(3)} · Z ${lastPickHit.globalXyz[2].toFixed(3)}`;
  } else if (activeTool === 'measure-2pt' && measurePoints.length >= 2) {
    const a = measurePoints[measurePoints.length - 2].globalXyz;
    const b = measurePoints[measurePoints.length - 1].globalXyz;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const d3 = Math.hypot(dx, dy, dz);
    const d2 = Math.hypot(dx, dy);
    const slopeDeg = (Math.atan2(Math.abs(dz), Math.max(d2, 1e-9)) * 180) / Math.PI;
    measureSummary = `Δ = ${d3.toFixed(3)} ${currentUnit()} · ΔZ ${dz >= 0 ? '+' : ''}${dz.toFixed(3)} ${currentUnit()} · ${slopeDeg.toFixed(1)}°`;
  } else if (activeTool === 'measure-3pt' && measurePoints.length >= 3) {
    const p0 = measurePoints[measurePoints.length - 3].globalXyz;
    const p1 = measurePoints[measurePoints.length - 2].globalXyz;
    const p2 = measurePoints[measurePoints.length - 1].globalXyz;
    const u = [p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]];
    const v = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const lu = Math.hypot(u[0], u[1], u[2]) || 1;
    const lv = Math.hypot(v[0], v[1], v[2]) || 1;
    const deg = (Math.acos(Math.max(-1, Math.min(1, dot / (lu * lv)))) * 180) / Math.PI;
    measureSummary = `∠ = ${deg.toFixed(2)}°`;
  } else if (activeTool === 'measure-polyline' && measurePoints.length >= 2) {
    let total = 0;
    for (let i = 1; i < measurePoints.length; ++i) {
      const a = measurePoints[i - 1].globalXyz;
      const b = measurePoints[i].globalXyz;
      total += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    }
    measureSummary = `${measurePoints.length} pts · L = ${total.toFixed(3)} ${currentUnit()}`;
  }

  return (
    <div
      className="vp-tool-strip"
      onMouseDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      {isPolySeg ? (
        <>
          <span className="vp-tool-tag">
            <ScissorsLassoIcon size={12} />
            <span>Segment</span>
          </span>
          <SegmentedControl
            accentActive
            value={activeTool}
            options={[
              { value: 'segment-polygon', label: 'Polygon', icon: <Pentagon size={12} />, title: 'Click vertices to draw a polygon (right-click to close)' },
              { value: 'segment-rect', label: 'Rect', icon: <SquareDashed size={12} />, title: 'Drag a rectangular selection region' },
              { value: 'segment-lasso', label: 'Lasso', icon: <Lasso size={12} />, title: 'Freehand lasso selection' },
            ]}
            onChange={(m) => setActiveTool(m)}
          />
          <button
            type="button"
            className={`mini-btn${segPreviewHighlight ? ' active' : ''}`}
            title="Highlight points inside the selection region in real time"
            onClick={() => setSegPreviewHighlight(!segPreviewHighlight)}
          >
            <Highlighter size={12} />
            <span>Highlight</span>
          </button>
          <button
            type="button"
            className="mini-btn primary"
            disabled={segPolyNdc.length < 3}
            title="Keep only points inside the polygon"
            onClick={() => void executeSegmentationAction('in')}
          >
            <Crop size={12} />
            <span>Keep In</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            disabled={segPolyNdc.length < 3}
            title="Remove points inside the polygon (keep outside)"
            onClick={() => void executeSegmentationAction('out')}
          >
            <Scissors size={12} />
            <span>Keep Out</span>
          </button>
          <button
            type="button"
            className="mini-btn accent"
            disabled={segPolyNdc.length < 3}
            title="Split into two clouds: inside and outside the polygon (like CloudCompare)"
            onClick={() => void executeSegmentationAction('split')}
          >
            <Columns2 size={12} />
            <span>Split</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            disabled={segPolyNdc.length === 0}
            title="Clear selection"
            onClick={clearSegSelection}
          >
            <Trash2 size={12} />
          </button>
          <button
            type="button"
            className="mini-btn"
            title="Open full Interactive Tools panel"
            onClick={() => openToolsTab('segment')}
          >
            <SlidersHorizontal size={12} />
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setActiveTool('navigate')}
          >
            <Check size={12} />
            <span>Done</span>
          </button>
          <span className="vp-tool-summary mono">
            {activeTool === 'segment-polygon'
              ? segPolyNdc.length < 3
                ? `${segPolyNdc.length} pts · Click add · Right-click close`
                : segPolyClosed
                  ? `${segPolyNdc.length} pts · Closed`
                  : `${segPolyNdc.length} pts · Right-click close`
              : activeTool === 'segment-rect'
                ? segPolyNdc.length >= 3
                  ? 'Box ready'
                  : 'Drag to draw box'
                : segPolyNdc.length >= 3
                  ? `${segPolyNdc.length} pts · Ready`
                  : 'Drag freehand lasso'}
          </span>
        </>
      ) : activeTool === 'segment-brush' ? (
        <>
          <span className="vp-tool-tag">
            <Paintbrush size={12} />
            <span>3D Brush</span>
          </span>
          <SegmentedControl
            accentActive
            value={brushEraseMode ? 'erase' : 'paint'}
            options={[
              { value: 'paint', label: 'Paint', icon: <Paintbrush size={12} /> },
              { value: 'erase', label: 'Erase', icon: <Eraser size={12} /> },
            ]}
            onChange={(v) => setBrushEraseMode(v === 'erase')}
          />
          <div style={{ width: 96 }}>
            <NumberScrubber
              label="R"
              unit={unit}
              value={brushRadius}
              min={0.05}
              max={100}
              step={0.1}
              precision={2}
              onChange={setBrushRadius}
            />
          </div>
          <button
            type="button"
            className="mini-btn primary"
            disabled={brushStrokes.length === 0}
            onClick={() => void executeSegmentationAction('in')}
          >
            <Crop size={12} />
            <span>Extract</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            disabled={brushStrokes.length === 0}
            onClick={() => void executeSegmentationAction('out')}
          >
            <Scissors size={12} />
            <span>Remove</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            disabled={brushStrokes.length === 0}
            title="Clear brush strokes"
            onClick={clearSegSelection}
          >
            <Trash2 size={12} />
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setActiveTool('navigate')}
          >
            <Check size={12} />
            <span>Done</span>
          </button>
        </>
      ) : activeTool === 'gizmo' ? (
        <>
          <span className="vp-tool-tag">
            <TransformGizmoIcon size={12} />
            <span>Gizmo</span>
          </span>
          <SegmentedControl
            accentActive
            value={gizmoMode}
            options={[
              { value: 'translate', label: 'Move', icon: <Move size={12} />, title: 'Move / Translate (G)' },
              { value: 'rotate', label: 'Rotate', icon: <RotateCw size={12} />, title: 'Rotate (R)' },
              { value: 'scale', label: 'Scale', icon: <Maximize2 size={12} />, title: 'Scale (S)' },
            ]}
            onChange={setGizmoMode}
          />
          <SegmentedControl
            value={gizmoSpace}
            options={[
              { value: 'world', label: 'World', icon: <Globe size={12} /> },
              { value: 'local', label: 'Local', icon: <Box size={12} /> },
            ]}
            onChange={setGizmoSpace}
          />
          <button
            type="button"
            className={`mini-btn${gizmoSnapEnabled ? ' active' : ''}`}
            onClick={() => setGizmoSnapEnabled(!gizmoSnapEnabled)}
          >
            <Magnet size={12} />
            <span>Snap</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setActiveTool('navigate')}
          >
            <Check size={12} />
            <span>Done</span>
          </button>
        </>
      ) : activeTool !== 'navigate' ? (
        <>
          <span className="vp-tool-tag">
            {activeTool === 'pick-inspect' ? (
              <Crosshair size={12} />
            ) : activeTool === 'measure-2pt' ? (
              <Ruler size={12} />
            ) : activeTool === 'measure-3pt' ? (
              <DraftingCompass size={12} />
            ) : (
              <Activity size={12} />
            )}
            <span>
              {activeTool === 'pick-inspect'
                ? 'Inspect'
                : activeTool === 'measure-2pt'
                  ? 'Distance'
                  : activeTool === 'measure-3pt'
                    ? 'Angle'
                    : 'Profile'}
            </span>
          </span>
          <span className="vp-tool-readout">{measureSummary}</span>
          {activeTool === 'measure-polyline' && measurePoints.length >= 2 && (
            <button
              type="button"
              className="mini-btn primary"
              onClick={() => {
                void computeElevationProfileAction();
                openToolsTab('measure');
              }}
            >
              <TrendingUp size={12} />
              <span>Sample Profile</span>
            </button>
          )}
          <button
            type="button"
            className="mini-btn"
            disabled={measurePoints.length === 0}
            title="Clear points"
            onClick={clearMeasurePoints}
          >
            <Trash2 size={12} />
          </button>
          <button
            type="button"
            className="mini-btn"
            title="Open detailed measurements & annotations"
            onClick={() => openToolsTab('measure')}
          >
            <SlidersHorizontal size={12} />
            <span>Details…</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setActiveTool('navigate')}
          >
            <Check size={12} />
            <span>Done</span>
          </button>
        </>
      ) : (
        <>
          <span className="vp-tool-tag">
            <ClipBoxIcon size={12} />
            <span>Clip Box</span>
          </span>
          <button type="button" className="mini-btn" onClick={fitClipBoxToSelectionAction}>
            <Focus size={12} />
            <span>Fit</span>
          </button>
          <button
            type="button"
            className="mini-btn primary"
            onClick={() => void extractClipBoxAction(false)}
          >
            <Crop size={12} />
            <span>Extract In</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => void extractClipBoxAction(true)}
          >
            <Columns2 size={12} />
            <span>Split In/Out</span>
          </button>
          <button
            type="button"
            className={`mini-btn${clipBox.invert ? ' active' : ''}`}
            onClick={() => updateClipBox({ invert: !clipBox.invert })}
          >
            <ArrowLeftRight size={12} />
            <span>Invert</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            title="Repeat Slice & Box Controls"
            onClick={() => openToolsTab('clip')}
          >
            <Layers size={12} />
            <span>Slice…</span>
          </button>
          <button
            type="button"
            className="mini-btn"
            title="Hide Clip Box"
            onClick={() => setClipBoxEnabled(false)}
          >
            <X size={12} />
          </button>
        </>
      )}
    </div>
  );
};
