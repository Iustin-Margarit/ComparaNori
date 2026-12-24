import React, { useState } from 'react';
import {
  Box,
  Camera,
  Columns2,
  Crop,
  Crosshair,
  Download,
  DraftingCompass,
  Focus,
  Lasso,
  Layers,
  Maximize2,
  MousePointer2,
  Move,
  Paintbrush,
  Pentagon,
  RotateCcw,
  RotateCw,
  Ruler,
  Scissors,
  SquareDashed,
  Trash2,
  TrendingUp,
} from 'lucide-react';
import {
  computePolylineMetrics,
  computeThreePointMeasurement,
  computeTwoPointMeasurement,
} from '@engine/tools/interactiveMath';
import {
  captureAndSaveScreenshotAction,
  computeElevationProfileAction,
  executeSegmentationAction,
  exportAnnotationsCsvAction,
  exportElevationProfileAction,
  extractClipBoxAction,
  fitClipBoxToSelectionAction,
  repeatSliceAction,
} from '@ui/actions/workspaceActions';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore, type ActiveToolMode } from '@ui/stores/toolStore';
import { SegmentedControl, rangeFill } from '@ui/components/ui';

export const ToolsPanel: React.FC = () => {
  const unit = useSceneStore((s) => s.lengthUnit);
  const tab = useToolStore((s) => s.toolsTab);
  const setTab = useToolStore((s) => s.setToolsTab);
  const [labelDraft, setLabelDraft] = useState('');

  const activeTool = useToolStore((s) => s.activeTool);
  const setActiveTool = useToolStore((s) => s.setActiveTool);

  const lastPickHit = useToolStore((s) => s.lastPickHit);
  const annotations = useToolStore((s) => s.annotations);
  const addAnnotation = useToolStore((s) => s.addAnnotation);
  const removeAnnotation = useToolStore((s) => s.removeAnnotation);
  const clearAnnotations = useToolStore((s) => s.clearAnnotations);

  const measurePoints = useToolStore((s) => s.measurePoints);
  const clearMeasurePoints = useToolStore((s) => s.clearMeasurePoints);
  const polylineClosed = useToolStore((s) => s.polylineClosed);
  const setPolylineClosed = useToolStore((s) => s.setPolylineClosed);
  const corridorWidth = useToolStore((s) => s.corridorWidth);
  const setCorridorWidth = useToolStore((s) => s.setCorridorWidth);
  const elevationProfile = useToolStore((s) => s.elevationProfile);

  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const setClipBoxEnabled = useToolStore((s) => s.setClipBoxEnabled);
  const clipBoxShowHandles = useToolStore((s) => s.clipBoxShowHandles);
  const setClipBoxShowHandles = useToolStore((s) => s.setClipBoxShowHandles);
  const clipBox = useToolStore((s) => s.clipBox);
  const updateClipBox = useToolStore((s) => s.updateClipBox);
  const repeatSlice = useToolStore((s) => s.repeatSlice);
  const setRepeatSliceConfig = useToolStore((s) => s.setRepeatSliceConfig);
  const sliceContours = useToolStore((s) => s.sliceContours);
  const setSliceContours = useToolStore((s) => s.setSliceContours);

  const segPolyNdc = useToolStore((s) => s.segPolyNdc);
  const segPreviewHighlight = useToolStore((s) => s.segPreviewHighlight);
  const setSegPreviewHighlight = useToolStore((s) => s.setSegPreviewHighlight);
  const brushRadius = useToolStore((s) => s.brushRadius);
  const setBrushRadius = useToolStore((s) => s.setBrushRadius);
  const brushEraseMode = useToolStore((s) => s.brushEraseMode);
  const setBrushEraseMode = useToolStore((s) => s.setBrushEraseMode);
  const brushStrokes = useToolStore((s) => s.brushStrokes);
  const clearSegSelection = useToolStore((s) => s.clearSegSelection);

  const gizmoMode = useToolStore((s) => s.gizmoMode);
  const setGizmoMode = useToolStore((s) => s.setGizmoMode);
  const gizmoSpace = useToolStore((s) => s.gizmoSpace);
  const setGizmoSpace = useToolStore((s) => s.setGizmoSpace);
  const gizmoSnapEnabled = useToolStore((s) => s.gizmoSnapEnabled);
  const setGizmoSnapEnabled = useToolStore((s) => s.setGizmoSnapEnabled);
  const gizmoTranslateSnap = useToolStore((s) => s.gizmoTranslateSnap);
  const gizmoRotateSnapDeg = useToolStore((s) => s.gizmoRotateSnapDeg);
  const gizmoScaleSnap = useToolStore((s) => s.gizmoScaleSnap);
  const updateGizmoSnaps = useToolStore((s) => s.updateGizmoSnaps);

  const screenshotConfig = useToolStore((s) => s.screenshotConfig);
  const updateScreenshotConfig = useToolStore((s) => s.updateScreenshotConfig);

  const selectedIds = useSceneStore((s) => s.selectedIds);
  const entities = useSceneStore((s) => s.entities);
  const resetTransform = useSceneStore((s) => s.resetTransform);
  const selectedCloud = selectedIds
    .map((id) => entities[id])
    .find((e) => e?.kind === 'pointcloud');

  const toolButton = (mode: ActiveToolMode, label: string, icon?: React.ReactNode) => (
    <button
      className={`mini-btn ${activeTool === mode ? 'active' : ''}`}
      onClick={() => setActiveTool(activeTool === mode ? 'navigate' : mode)}
    >
      {icon}
      <span>{label}</span>
    </button>
  );

  const m2 =
    measurePoints.length === 2
      ? computeTwoPointMeasurement(measurePoints[0].globalXyz, measurePoints[1].globalXyz)
      : null;
  const m3 =
    measurePoints.length === 3
      ? computeThreePointMeasurement(
          measurePoints[0].globalXyz,
          measurePoints[1].globalXyz,
          measurePoints[2].globalXyz
        )
      : null;
  const mPoly =
    measurePoints.length >= 2
      ? computePolylineMetrics(
          measurePoints.map((p) => p.globalXyz),
          polylineClosed
        )
      : null;

  const handleSaveLabel = () => {
    if (!lastPickHit || !lastPickHit.hit) return;
    const label = labelDraft.trim() || `PT_${annotations.length + 1}`;
    addAnnotation({
      label,
      entityId: lastPickHit.entityId,
      entityName: lastPickHit.entityName,
      localXyz: lastPickHit.localXyz,
      worldXyz: lastPickHit.worldXyz,
      globalXyz: lastPickHit.globalXyz,
      rgb: lastPickHit.rgb,
      hasRgb: lastPickHit.hasRgb,
      scalar: lastPickHit.scalar,
      visible: true,
    });
    setLabelDraft('');
  };

  const renderProfileChart = () => {
    if (!elevationProfile || !elevationProfile.ok) return null;
    const valid = elevationProfile.bins.filter((b) => b.count > 0);
    if (valid.length < 2) return null;
    const W = 265, H = 105, pL = 34, pR = 8, pT = 10, pB = 18;
    const pw = W - pL - pR, ph = H - pT - pB;
    const minZ = elevationProfile.minZ + elevationProfile.globalZShift;
    const maxZ = elevationProfile.maxZ + elevationProfile.globalZShift;
    const zRng = Math.max(maxZ - minZ, 1e-4);
    const len = Math.max(elevationProfile.totalLength, 1e-4);
    const tx = (d: number) => pL + (d / len) * pw;
    const ty = (z: number) => pT + ph - ((z - minZ) / zRng) * ph;

    const meanPts = valid
      .map((b) => `${tx(b.distance).toFixed(1)},${ty(b.meanZ + elevationProfile.globalZShift).toFixed(1)}`)
      .join(' ');
    const envTop = valid
      .map((b) => `${tx(b.distance).toFixed(1)},${ty(b.maxZ + elevationProfile.globalZShift).toFixed(1)}`)
      .join(' ');
    const envBot = [...valid]
      .reverse()
      .map((b) => `${tx(b.distance).toFixed(1)},${ty(b.minZ + elevationProfile.globalZShift).toFixed(1)}`)
      .join(' ');

    return (
      <div className="profile-chart-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} className="profile-svg">
          <rect width={W} height={H} fill="var(--chart-bg)" rx="4" />
          <line x1={pL} y1={pT} x2={pL} y2={pT + ph} stroke="var(--border)" />
          <line x1={pL} y1={pT + ph} x2={pL + pw} y2={pT + ph} stroke="var(--border)" />
          <polygon points={`${envTop} ${envBot}`} fill="var(--accent-soft)" />
          <polyline points={meanPts} fill="none" stroke="var(--accent)" strokeWidth="1.8" />
          <text x={pL - 4} y={pT + 7} fill="var(--chart-axis)" fontSize="8.5" textAnchor="end" fontFamily="var(--font-mono)">
            {maxZ.toFixed(1)}
          </text>
          <text x={pL - 4} y={pT + ph} fill="var(--chart-axis)" fontSize="8.5" textAnchor="end" fontFamily="var(--font-mono)">
            {minZ.toFixed(1)}
          </text>
          <text x={pL} y={H - 5} fill="var(--chart-axis)" fontSize="8.5" fontFamily="var(--font-mono)">0{unit}</text>
          <text x={pL + pw} y={H - 5} fill="var(--chart-axis)" fontSize="8.5" textAnchor="end" fontFamily="var(--font-mono)">
            {elevationProfile.totalLength.toFixed(1)}{unit}
          </text>
        </svg>
      </div>
    );
  };

  return (
    <div className="panel-body inspector-scroll">
      <div style={{ marginBottom: 8 }}>
        <SegmentedControl
          fullWidth
          accentActive
          value={tab}
          options={[
            { value: 'measure', label: 'Measure', icon: <Ruler size={11} />, title: 'Pick & Measure' },
            { value: 'clip', label: 'Clip', icon: <Box size={11} />, title: 'Clip Box & Repeat-Slice' },
            { value: 'segment', label: 'Segment', icon: <Scissors size={11} />, title: 'Interactive Segmentation' },
            { value: 'gizmo', label: 'Gizmo', icon: <Move size={11} />, title: '3D Gizmo & High-Res Render' },
          ]}
          onChange={setTab}
        />
      </div>

      {tab === 'measure' && (
        <section className="insp-section">
          <div className="insp-title">Precision Point Picking &amp; Measurement</div>
          <div className="tool-grid-2">
            {toolButton('navigate', 'Navigate (Esc)', <MousePointer2 size={11} />)}
            {toolButton('pick-inspect', 'Inspect Point', <Crosshair size={11} />)}
            {toolButton('measure-2pt', '2-Pt Distance', <Ruler size={11} />)}
            {toolButton('measure-3pt', '3-Pt Angle/Area', <DraftingCompass size={11} />)}
            {toolButton('measure-polyline', 'Polyline / Profile', <TrendingUp size={11} />)}
            <button className="mini-btn" onClick={clearMeasurePoints}><Trash2 size={11} /><span>Clear Measure</span></button>
          </div>

          {lastPickHit && lastPickHit.hit && (
            <>
              <div className="insp-subtitle">Picked Point ({lastPickHit.entityName})</div>
              <div className="kv-grid">
                <span className="kv-key">Global (d64)</span>
                <span className="kv-val mono">
                  {lastPickHit.globalXyz.map((v) => v.toFixed(4)).join(', ')}
                </span>
                <span className="kv-key">Local (f32)</span>
                <span className="kv-val mono">
                  {lastPickHit.localXyz.map((v) => v.toFixed(4)).join(', ')}
                </span>
                <span className="kv-key">RGB / Scalar</span>
                <span className="kv-val mono">
                  {lastPickHit.hasRgb ? `${lastPickHit.rgb.join(',')}` : 'n/a'} • {lastPickHit.scalar.toFixed(4)}
                </span>
                {lastPickHit.hasNormal && (
                  <>
                    <span className="kv-key">Normal</span>
                    <span className="kv-val mono">
                      {lastPickHit.normal.map((v) => v.toFixed(3)).join(', ')}
                    </span>
                  </>
                )}
                {lastPickHit.hasIntensity && (
                  <>
                    <span className="kv-key">Intensity</span>
                    <span className="kv-val mono">{lastPickHit.intensity.toFixed(4)}</span>
                  </>
                )}
                {lastPickHit.hasClassification && (
                  <>
                    <span className="kv-key">Class / Index</span>
                    <span className="kv-val mono">
                      #{lastPickHit.classification} • pt {lastPickHit.pointIndex.toLocaleString()}
                    </span>
                  </>
                )}
                <span className="kv-key">Octree Pick</span>
                <span className="kv-val mono">
                  {lastPickHit.elapsedMs.toFixed(2)} ms ({lastPickHit.visitedNodes} nodes)
                </span>
              </div>

              <div className="ctrl-row" style={{ marginTop: 6 }}>
                <input
                  className="search-input"
                  placeholder={`Label (PT_${annotations.length + 1})`}
                  value={labelDraft}
                  onChange={(e) => setLabelDraft(e.target.value)}
                />
                <button className="mini-btn primary" onClick={handleSaveLabel}>+ Pin</button>
              </div>
            </>
          )}

          {m2 && activeTool === 'measure-2pt' && (
            <>
              <div className="insp-subtitle">2-Point 3D Distance</div>
              <div className="kv-grid">
                <span className="kv-key">3D Distance</span>
                <span className="kv-val mono">{m2.dist3d.toFixed(4)} {unit}</span>
                <span className="kv-key">Horizontal</span>
                <span className="kv-val mono">{m2.distHoriz.toFixed(4)} {unit}</span>
                <span className="kv-key">dX / dY / dZ</span>
                <span className="kv-val mono">
                  {m2.dx.toFixed(3)}, {m2.dy.toFixed(3)}, {m2.dz.toFixed(3)}
                </span>
                <span className="kv-key">Slope / Grade</span>
                <span className="kv-val mono">
                  {m2.slopeDeg.toFixed(2)}° ({Number.isFinite(m2.gradePct) ? `${m2.gradePct.toFixed(1)}%` : '∞'})
                </span>
              </div>
            </>
          )}

          {m3 && activeTool === 'measure-3pt' && (
            <>
              <div className="insp-subtitle">3-Point Angle & Triangle Area</div>
              <div className="kv-grid">
                <span className="kv-key">Angle ∠B</span>
                <span className="kv-val mono">{m3.angleDeg.toFixed(3)}°</span>
                <span className="kv-key">3D Area</span>
                <span className="kv-val mono">{m3.area.toFixed(4)} {unit}²</span>
                <span className="kv-key">Perimeter</span>
                <span className="kv-val mono">{m3.perimeter.toFixed(4)} {unit}</span>
              </div>
            </>
          )}

          {activeTool === 'measure-polyline' && (
            <>
              <div className="insp-subtitle">Polyline / 2D Elevation Profile</div>
              <div className="ctrl-row">
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={polylineClosed}
                    onChange={(e) => setPolylineClosed(e.target.checked)}
                  />
                  Closed Polygon
                </label>
                <button className="mini-btn" onClick={() => void computeElevationProfileAction()}>
                  Sample
                </button>
              </div>
              <div className="ctrl-row">
                <label>Corridor ({corridorWidth.toFixed(2)} {unit})</label>
                <input
                  type="range"
                  style={rangeFill(corridorWidth, 0.1, 10)}
                  min={0.1}
                  max={10}
                  step={0.1}
                  value={corridorWidth}
                  onChange={(e) => setCorridorWidth(Number(e.target.value))}
                />
              </div>
              {mPoly && (
                <div className="kv-grid">
                  <span className="kv-key">3D Length</span>
                  <span className="kv-val mono">{mPoly.totalLength3d.toFixed(3)} {unit}</span>
                  <span className="kv-key">Area (2D/3D)</span>
                  <span className="kv-val mono">
                    {mPoly.polygonArea2d.toFixed(2)} / {mPoly.polygonArea3d.toFixed(2)} {unit}²
                  </span>
                </div>
              )}
              {renderProfileChart()}
              {elevationProfile && elevationProfile.ok && (
                <div className="hist-actions" style={{ marginTop: 6 }}>
                  <button className="mini-btn" onClick={() => void exportElevationProfileAction('csv')}>
                    Export CSV
                  </button>
                  <button className="mini-btn" onClick={() => void exportElevationProfileAction('svg')}>
                    Export SVG
                  </button>
                </div>
              )}
            </>
          )}

          <div className="insp-subtitle">Persistent 3D Annotations ({annotations.length})</div>
          <div className="hist-actions" style={{ marginBottom: 6 }}>
            <button
              className="mini-btn"
              disabled={annotations.length === 0}
              onClick={() => void exportAnnotationsCsvAction()}
            >
              <Download size={11} /><span>Export Points CSV</span>
            </button>
            <button
              className="mini-btn danger"
              disabled={annotations.length === 0}
              onClick={clearAnnotations}
            >
              <Trash2 size={11} /><span>Clear All</span>
            </button>
          </div>
          {annotations.length > 0 && (
            <div className="labels-table-wrap">
              <table className="labels-table mono">
                <thead>
                  <tr>
                    <th>Label</th>
                    <th>Global X</th>
                    <th>Global Y</th>
                    <th>Global Z</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {annotations.map((a) => (
                    <tr key={a.id}>
                      <td>{a.label}</td>
                      <td>{a.globalXyz[0].toFixed(2)}</td>
                      <td>{a.globalXyz[1].toFixed(2)}</td>
                      <td>{a.globalXyz[2].toFixed(2)}</td>
                      <td>
                        <button className="mini-btn danger" onClick={() => removeAnnotation(a.id)}>
                          ×
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {tab === 'clip' && (
        <section className="insp-section">
          <div className="insp-title">Interactive 3D Clipping Box</div>
          <div className="hist-actions" style={{ marginBottom: 6 }}>
            <button
              className={`mini-btn ${clipBoxEnabled ? 'active' : 'primary'}`}
              onClick={() => {
                if (!clipBoxEnabled) fitClipBoxToSelectionAction();
                else setClipBoxEnabled(false);
              }}
            >
              <Box size={11} /><span>{clipBoxEnabled ? 'Disable Clip Box' : 'Enable & Fit Box'}</span>
            </button>
            <button className="mini-btn" onClick={fitClipBoxToSelectionAction}>
              <Focus size={11} /><span>Fit to Cloud</span>
            </button>
          </div>

          <div className="ctrl-row">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={clipBox.invert}
                onChange={(e) => updateClipBox({ invert: e.target.checked })}
              />
              Invert (Hide Inside)
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={clipBoxShowHandles}
                onChange={(e) => setClipBoxShowHandles(e.target.checked)}
              />
              3D Handles
            </label>
          </div>

          <div className="insp-subtitle">Center / Half-Size / Rotation (deg)</div>
          <div className="trs-grid">
            {(['CX', 'CY', 'CZ'] as const).map((lbl, idx) => (
              <label key={lbl}>
                {lbl}
                <input
                  type="number"
                  step={0.25}
                  value={Number(clipBox.center[idx].toFixed(3))}
                  onChange={(e) => {
                    const next: [number, number, number] = [...clipBox.center];
                    next[idx] = Number(e.target.value) || 0;
                    updateClipBox({ center: next });
                  }}
                />
              </label>
            ))}
            {(['HX', 'HY', 'HZ'] as const).map((lbl, idx) => (
              <label key={lbl}>
                {lbl}
                <input
                  type="number"
                  step={0.25}
                  min={0.05}
                  value={Number(clipBox.halfExtents[idx].toFixed(3))}
                  onChange={(e) => {
                    const next: [number, number, number] = [...clipBox.halfExtents];
                    next[idx] = Math.max(0.05, Number(e.target.value) || 0.05);
                    updateClipBox({ halfExtents: next });
                  }}
                />
              </label>
            ))}
            {(['Rx°', 'Ry°', 'Rz°'] as const).map((lbl, idx) => (
              <label key={lbl}>
                {lbl}
                <input
                  type="number"
                  step={1}
                  value={Number(clipBox.rotDeg[idx].toFixed(1))}
                  onChange={(e) => {
                    const next: [number, number, number] = [...clipBox.rotDeg];
                    next[idx] = Number(e.target.value) || 0;
                    updateClipBox({ rotDeg: next });
                  }}
                />
              </label>
            ))}
          </div>

          <div className="hist-actions" style={{ marginTop: 8 }}>
            <button className="mini-btn primary" onClick={() => void extractClipBoxAction(false)}>
              Extract Slice
            </button>
            <button className="mini-btn" onClick={() => void extractClipBoxAction(true)}>
              Split In / Out
            </button>
          </div>

          <div className="insp-subtitle">Repeat-Slice Batch Extractor</div>
          <div className="ctrl-row">
            <label>Slice Axis</label>
            <select
              value={repeatSlice.axisPreset}
              onChange={(e) =>
                setRepeatSliceConfig({ axisPreset: e.target.value as 'x' | 'y' | 'z' | 'custom' })
              }
            >
              <option value="z">Z Axis (Horizontal Floors)</option>
              <option value="x">X Axis (Cross Sections)</option>
              <option value="y">Y Axis (Cross Sections)</option>
            </select>
          </div>
          <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
            <label>
              Step ({unit})
              <input
                type="number"
                step={0.1}
                min={0.05}
                value={repeatSlice.step}
                onChange={(e) => setRepeatSliceConfig({ step: Math.max(0.05, Number(e.target.value) || 0.5) })}
              />
            </label>
            <label>
              Thickness ({unit})
              <input
                type="number"
                step={0.05}
                min={0.02}
                value={repeatSlice.thickness}
                onChange={(e) => setRepeatSliceConfig({ thickness: Math.max(0.02, Number(e.target.value) || 0.2) })}
              />
            </label>
          </div>
          <div className="ctrl-row" style={{ marginTop: 6 }}>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={repeatSlice.extractContours}
                onChange={(e) => setRepeatSliceConfig({ extractContours: e.target.checked })}
              />
              Extract 2D Envelope Contours
            </label>
          </div>
          <div className="hist-actions">
            <button className="mini-btn accent" onClick={() => void repeatSliceAction()}>
              <Layers size={11} /><span>Run Repeat-Slice</span>
            </button>
            <button
              className="mini-btn"
              disabled={sliceContours.length === 0}
              onClick={() => setSliceContours([])}
            >
              <Trash2 size={11} /><span>Clear Contours ({sliceContours.length})</span>
            </button>
          </div>
        </section>
      )}

      {tab === 'segment' && (
        <section className="insp-section">
          <div className="insp-title">Interactive SIMD Segmentation</div>
          <div className="tool-grid-2">
            {toolButton('segment-polygon', 'Polygon Scissors', <Pentagon size={11} />)}
            {toolButton('segment-rect', 'Rectangle', <SquareDashed size={11} />)}
            {toolButton('segment-lasso', 'Freehand Lasso', <Lasso size={11} />)}
            {toolButton('segment-brush', '3D Sphere Brush', <Paintbrush size={11} />)}
          </div>

          <div className="ctrl-row" style={{ marginTop: 6 }}>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={segPreviewHighlight}
                onChange={(e) => setSegPreviewHighlight(e.target.checked)}
              />
              Live GPU Highlight Preview
            </label>
            <button className="mini-btn" onClick={clearSegSelection}>Clear</button>
          </div>

          {activeTool === 'segment-brush' ? (
            <>
              <div className="ctrl-row">
                <label>Brush Radius ({brushRadius.toFixed(2)} {unit})</label>
                <input
                  type="range"
                  style={rangeFill(brushRadius, 0.1, 15)}
                  min={0.1}
                  max={15}
                  step={0.1}
                  value={brushRadius}
                  onChange={(e) => setBrushRadius(Number(e.target.value))}
                />
              </div>
              <div className="ctrl-row">
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={brushEraseMode}
                    onChange={(e) => setBrushEraseMode(e.target.checked)}
                  />
                  Erase Brush Mode
                </label>
                <span className="mono kv-key">{brushStrokes.length} strokes</span>
              </div>
            </>
          ) : (
            <div className="empty-hint" style={{ padding: '4px 0' }}>
              {activeTool === 'segment-polygon'
                ? `Click vertices in viewport (${segPolyNdc.length} pts).`
                : activeTool === 'segment-rect'
                  ? `Drag a rectangle in viewport (${segPolyNdc.length >= 3 ? 'ready' : 'draw'}).`
                  : activeTool === 'segment-lasso'
                    ? `Drag freehand lasso in viewport (${segPolyNdc.length} pts).`
                    : 'Choose Polygon, Rectangle, Lasso, or 3D Brush above.'}
            </div>
          )}

          <div className="insp-subtitle">Apply Split (Undoable via Ctrl+Z)</div>
          <div className="tool-grid-2">
            <button className="mini-btn primary" onClick={() => void executeSegmentationAction('in')}>
              <Crop size={11} /><span>Keep Inside</span>
            </button>
            <button className="mini-btn" onClick={() => void executeSegmentationAction('out')}>
              <Scissors size={11} /><span>Keep Outside</span>
            </button>
            <button className="mini-btn accent" onClick={() => void executeSegmentationAction('split')}>
              <Columns2 size={11} /><span>Split In &amp; Out</span>
            </button>
            <button className="mini-btn danger" onClick={() => void executeSegmentationAction('out')}>
              <Trash2 size={11} /><span>Delete Selected</span>
            </button>
          </div>
        </section>
      )}

      {tab === 'gizmo' && (
        <section className="insp-section">
          <div className="insp-title">Interactive 3D Transform Gizmo</div>
          <div className="ctrl-row">
            <button
              className={`mini-btn ${activeTool === 'gizmo' ? 'active' : 'primary'}`}
              onClick={() => setActiveTool(activeTool === 'gizmo' ? 'navigate' : 'gizmo')}
            >
              {activeTool === 'gizmo' ? 'Disable 3D Gizmo' : 'Activate 3D Gizmo'}
            </button>
            <button
              className="mini-btn"
              disabled={!selectedCloud}
              onClick={() => selectedCloud && resetTransform(selectedCloud.id)}
            >
              <RotateCcw size={11} /><span>Reset</span>
            </button>
          </div>

          <div className="tab-strip" style={{ marginTop: 6 }}>
            <button
              className={`mini-btn ${gizmoMode === 'translate' ? 'active' : ''}`}
              onClick={() => {
                setGizmoMode('translate');
                setActiveTool('gizmo');
              }}
            >
              <Move size={11} /><span>Move (G)</span>
            </button>
            <button
              className={`mini-btn ${gizmoMode === 'rotate' ? 'active' : ''}`}
              onClick={() => {
                setGizmoMode('rotate');
                setActiveTool('gizmo');
              }}
            >
              <RotateCw size={11} /><span>Rotate (R)</span>
            </button>
            <button
              className={`mini-btn ${gizmoMode === 'scale' ? 'active' : ''}`}
              onClick={() => {
                setGizmoMode('scale');
                setActiveTool('gizmo');
              }}
            >
              <Maximize2 size={11} /><span>Scale (S)</span>
            </button>
          </div>

          <div className="ctrl-row">
            <label>Coordinate Space</label>
            <select
              value={gizmoSpace}
              onChange={(e) => setGizmoSpace(e.target.value as 'world' | 'local')}
            >
              <option value="world">World Axes (X/Y/Z)</option>
              <option value="local">Local Cloud Axes</option>
            </select>
          </div>

          <div className="ctrl-row">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={gizmoSnapEnabled}
                onChange={(e) => setGizmoSnapEnabled(e.target.checked)}
              />
              Numeric Snap
            </label>
          </div>

          <div className="trs-grid">
            <label>
              Move ({unit})
              <input
                type="number"
                step={0.05}
                min={0.01}
                value={gizmoTranslateSnap}
                onChange={(e) => updateGizmoSnaps({ translate: Math.max(0.01, Number(e.target.value) || 0.1) })}
              />
            </label>
            <label>
              Rot (°)
              <input
                type="number"
                step={1}
                min={1}
                value={gizmoRotateSnapDeg}
                onChange={(e) => updateGizmoSnaps({ rotateDeg: Math.max(1, Number(e.target.value) || 5) })}
              />
            </label>
            <label>
              Scale
              <input
                type="number"
                step={0.05}
                min={0.01}
                value={gizmoScaleSnap}
                onChange={(e) => updateGizmoSnaps({ scale: Math.max(0.01, Number(e.target.value) || 0.1) })}
              />
            </label>
          </div>

          <div className="insp-subtitle">High-Res Render & Screenshot Export</div>
          <div className="tab-strip">
            {([1, 2, 4] as const).map((sc) => (
              <button
                key={sc}
                className={`mini-btn ${screenshotConfig.scale === sc ? 'active' : ''}`}
                onClick={() => updateScreenshotConfig({ scale: sc })}
              >
                {sc}x Res
              </button>
            ))}
          </div>
          <div className="ctrl-row">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={screenshotConfig.transparentBg}
                onChange={(e) => updateScreenshotConfig({ transparentBg: e.target.checked })}
              />
              Transparent Background (PNG Alpha)
            </label>
          </div>
          <div className="ctrl-row">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={screenshotConfig.showScaleBar}
                onChange={(e) => updateScreenshotConfig({ showScaleBar: e.target.checked })}
              />
              Scale Bar
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={screenshotConfig.showTriad}
                onChange={(e) => updateScreenshotConfig({ showTriad: e.target.checked })}
              />
              Axis Triad
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={screenshotConfig.showColorBar}
                onChange={(e) => updateScreenshotConfig({ showColorBar: e.target.checked })}
              />
              Color Bar
            </label>
          </div>
          <button
            className="mini-btn primary"
            style={{ width: '100%', marginTop: 4, padding: '6px 8px' }}
            onClick={() => void captureAndSaveScreenshotAction()}
          >
            <Camera size={12} />
            <span>Capture &amp; Save {screenshotConfig.scale}x PNG Render</span>
          </button>
        </section>
      )}
    </div>
  );
};
