import { currentUnit } from '@shared/units';
import React, { useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Check,
  Copy,
  Download,
  Eye,
  EyeOff,
  Focus,
  Folder,
  Layers,
  Loader2,
  Move,
  RotateCcw,
  Save,
  Wrench,
} from 'lucide-react';
import type {
  ColorDisplayMode,
  ColorRampId,
  MeshShadingMode,
  RasterizerMode,
} from '@shared/ipc';
import {
  buildTrsMatrix4,
  formatMatrix4Text,
  invertAffineMat4,
  parseMatrix4Text,
  entityGlobalShift,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { isLostItem, useLostItemsStore } from '@ui/stores/lostItems';
import { planReopen, reopenLabel, reopenLostAction } from '@ui/actions/lostItemActions';
import { copyWithFeedback } from '@ui/feedback';
import { carriedScalarField, displayedHistogramField } from '@ui/components/histogramBinding';
import {
  exportSelectedMeshAction,
  fitCameraToSelectionOrAll,
  mergeSelectedCloudsAction,
  requestViewportRemount,
  saveSelectedAction,
  saveSelectedCnoriAction,
  showScalarFieldAction,
  showableScalarFields,
} from '@ui/actions/workspaceActions';
import { APP_NAME, CACHE_EXT } from '@shared/appIdentity';
import { focusDockPanel, openToolsTab, selectWorkbench } from '@ui/dockApi';
import { colorModePatch } from '@ui/components/colorRange';
import {
  CollapsibleSection,
  ColorRampPicker,
  EmptyState,
  MeshTriangleIcon,
  NumberScrubber,
  PointCloudIcon,
  PolylineIcon,
  SegmentedControl,
  SliderField,
  ToggleSwitch,
} from '@ui/components/ui';

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function formatCompact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function rgbTupleToHex(rgb: [number, number, number]): string {
  const c = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v * 255)))
      .toString(16)
      .padStart(2, '0');
  return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`;
}

function hexToRgbTuple(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [0.78, 0.88, 0.98];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [r, g, b];
}

/** 11.0 review U-10.6: a whole-metre shift (the usual case) prints without ".00", so it fits. */
function fmtShift(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
}

export const InspectorPanel: React.FC = () => {
  const unit = useSceneStore((s) => s.lengthUnit);
  const entities = useSceneStore((s) => s.entities);
  const projectPath = useSceneStore((s) => s.currentProjectPath);
  const lostIds = useLostItemsStore((s) => s.ids);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const renderSettings = useSceneStore((s) => s.renderSettings);
  const preferredBackend = useSceneStore((s) => s.preferredBackend);
  const sysInfo = useSceneStore((s) => s.sysInfo);
  const gpuInfo = useSceneStore((s) => s.gpuInfo);

  const updateCloudDisplay = useSceneStore((s) => s.updateCloudDisplay);
  const updateMeshDisplay = useSceneStore((s) => s.updateMeshDisplay);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);
  const setPreferredBackend = useSceneStore((s) => s.setPreferredBackend);
  const applyMatrixTransform = useSceneStore((s) => s.applyMatrixTransform);
  const resetTransform = useSceneStore((s) => s.resetTransform);
  const toggleVisibility = useSceneStore((s) => s.toggleVisibility);
  const createGroup = useSceneStore((s) => s.createGroup);
  const setTransformModalOpen = useSceneStore((s) => s.setTransformModalOpen);
  const log = useSceneStore((s) => s.log);

  // Transform Editor state
  const [txMode, setTxMode] = useState<'trs' | 'matrix'>('trs');
  const [tx, setTx] = useState(0);
  const [ty, setTy] = useState(0);
  const [tz, setTz] = useState(0);
  const [rx, setRx] = useState(0);
  const [ry, setRy] = useState(0);
  const [rz, setRz] = useState(0);
  const [matText, setMatText] = useState('1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1');
  const [applyInverse, setApplyInverse] = useState(false);
  const [copiedShift, setCopiedShift] = useState(false);

  const selectedEntity = useMemo(() => {
    if (selectedIds.length === 0) return null;
    return entities[selectedIds[0]] ?? null;
  }, [entities, selectedIds]);

  // 10.12 P2-11: a new selection starts at the top, so its header card is in view.
  const scrollRef = useRef<HTMLDivElement>(null);
  const selectionKey = selectedIds.join('|');
  useLayoutEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [selectionKey]);

  const isMulti = selectedIds.length > 1;
  const isCloud = selectedEntity?.kind === 'pointcloud' && selectedEntity.octreeMeta !== null;
  const isMesh = selectedEntity?.kind === 'mesh' && !!selectedEntity.meshSummary;
  const isPolylines = selectedEntity?.kind === 'polylines' && !!selectedEntity.vectorData;
  // 11.0 review U-10.4: the ramp and its limits matter only when a field is on screen (SF, Z, or
  // Auto on a cloud without RGB); Z limits are shown in global coordinates.
  const shownField = selectedEntity && isCloud ? displayedHistogramField(selectedEntity) : null;
  const autoShowsField =
    isCloud && selectedEntity?.display.colorMode === 'auto' && !selectedEntity.octreeMeta?.hasRgb;
  const rampInUse = shownField !== null || autoShowsField;
  const rampField = shownField ?? (autoShowsField && selectedEntity ? carriedScalarField(selectedEntity.octreeMeta) : null);
  const rampOffset = rampField === 'Z' && selectedEntity ? (entityGlobalShift(selectedEntity)?.[2] ?? 0) : 0;
  const isLost = isLostItem(selectedEntity, lostIds);
  const lostReopen = isLost && selectedEntity ? planReopen(entities, projectPath, [selectedEntity.id]) : null;
  const isVerifying =
    !isLost &&
    selectedEntity?.kind === 'pointcloud' &&
    selectedEntity.octreeMeta !== null &&
    selectedEntity.cloudId === null;

  const handleApplyTransform = () => {
    if (!selectedEntity) return;
    let delta: number[] | null = null;
    if (txMode === 'trs') {
      delta = buildTrsMatrix4(tx, ty, tz, rx, ry, rz);
    } else {
      delta = parseMatrix4Text(matText);
      if (!delta) {
        log('error', 'Could not parse 16 numeric values from 4x4 matrix text.');
        return;
      }
    }

    if (applyInverse) {
      const inv = invertAffineMat4(delta);
      if (!inv) {
        log('error', 'Matrix is singular and cannot be inverted.');
        return;
      }
      delta = inv;
    }

    applyMatrixTransform(
      selectedEntity.id,
      delta,
      `${applyInverse ? 'Inverse ' : ''}Transform ${selectedEntity.name}`
    );
  };

  const handleRasterizerChange = (mode: RasterizerMode) => {
    updateRenderSettings({ rasterizerMode: mode });
    if (mode === 'webgl2' && preferredBackend !== 'webgl2') {
      setPreferredBackend('webgl2');
      requestViewportRemount();
    } else if (mode !== 'webgl2' && preferredBackend !== 'webgpu') {
      setPreferredBackend('webgpu');
      requestViewportRemount();
    }
  };

  const copyShift = (shift: readonly [number, number, number]) => {
    const text = shift.map((v) => v.toFixed(4)).join(', ');
    void copyWithFeedback(text, 'the global shift').then((ok) => {
      if (!ok) return;
      setCopiedShift(true);
      window.setTimeout(() => setCopiedShift(false), 1400);
    });
  };


  const renderGlobalRendererCard = () => (
    <CollapsibleSection title="3D Renderer & GPU" defaultOpen={!selectedEntity} storageKey="insp-gpu">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        <span className="ui-slider-label">Pipeline</span>
        <SegmentedControl
          fullWidth
          accentActive
          value={renderSettings.rasterizerMode}
          options={[
            { value: 'webgpu-hqs', label: 'HQS' },
            { value: 'webgpu-fast', label: 'Fast' },
            { value: 'webgl2', label: 'WebGL 2' },
          ]}
          onChange={handleRasterizerChange}
        />
      </div>

      <SliderField
        label="Point Size"
        value={renderSettings.pointSize}
        min={1}
        max={5}
        step={1}
        unit="px"
        onChange={(pointSize) => updateRenderSettings({ pointSize })}
      />

      <ToggleSwitch
        label="Eye-Dome Lighting (EDL)"
        checked={renderSettings.edlEnabled}
        onChange={(edlEnabled) => updateRenderSettings({ edlEnabled })}
      />

      {renderSettings.edlEnabled && (
        <SliderField
          label="EDL Strength"
          value={renderSettings.edlStrength}
          min={0.2}
          max={2.8}
          step={0.1}
          precision={1}
          onChange={(edlStrength) => updateRenderSettings({ edlStrength })}
        />
      )}

      <SliderField
        label="LOD Point Budget"
        value={renderSettings.pointBudget}
        min={1_000_000}
        max={25_000_000}
        step={1_000_000}
        formatValue={(v) => `${(v / 1e6).toFixed(0)}M`}
        onChange={(pointBudget) => updateRenderSettings({ pointBudget })}
      />

      {sysInfo && (
        <div className="kv-grid" style={{ paddingTop: 4, borderTop: '1px solid var(--border-subtle)' }}>
          <span className="kv-key">CPU / SIMD</span>
          <span className="kv-val mono">
            {sysInfo.logicalCores}T · {sysInfo.simdLevel}
          </span>
          <span className="kv-key">GPU</span>
          <span className="kv-val mono truncate" title={gpuInfo?.description ?? ''}>
            {gpuInfo ? `${gpuInfo.backend.toUpperCase()} · ${gpuInfo.vendor || gpuInfo.description}` : '…'}
          </span>
        </div>
      )}
    </CollapsibleSection>
  );

  const renderTransformCard = () => {
    if (!selectedEntity) return null;
    return (
      <CollapsibleSection
        title="Transform"
        defaultOpen={false}
        storageKey="insp-transform"
        headerAction={
          <button
            type="button"
            className="mini-btn"
            title="Open Full Transform Modal (Ctrl+T)"
            onClick={() => setTransformModalOpen(true)}
          >
            Modal
          </button>
        }
      >
        <SegmentedControl
          fullWidth
          accentActive
          value={txMode}
          options={[
            { value: 'trs', label: 'Move / Rotate' },
            { value: 'matrix', label: '4×4 Matrix' },
          ]}
          onChange={setTxMode}
        />

        {txMode === 'trs' ? (
          <div className="trs-grid">
            <NumberScrubber label="X" unit={unit} value={tx} step={0.1} precision={2} onChange={setTx} />
            <NumberScrubber label="Y" unit={unit} value={ty} step={0.1} precision={2} onChange={setTy} />
            <NumberScrubber label="Z" unit={unit} value={tz} step={0.1} precision={2} onChange={setTz} />
            <NumberScrubber label="Rx" unit="°" value={rx} step={1} precision={1} onChange={setRx} />
            <NumberScrubber label="Ry" unit="°" value={ry} step={1} precision={1} onChange={setRy} />
            <NumberScrubber label="Rz" unit="°" value={rz} step={1} precision={1} onChange={setRz} />
          </div>
        ) : (
          <textarea
            className="matrix-textarea mono"
            rows={4}
            value={matText}
            onChange={(e) => setMatText(e.target.value)}
            placeholder="Paste 4×4 matrix…"
          />
        )}

        <ToggleSwitch
          label="Apply Inverse"
          checked={applyInverse}
          onChange={setApplyInverse}
        />

        <div style={{ display: 'flex', gap: 5 }}>
          <button
            type="button"
            className="ui-btn primary sm"
            style={{ flex: 1 }}
            onClick={handleApplyTransform}
          >
            Apply Delta
          </button>
          <button
            type="button"
            className="ui-btn sm"
            title="Reset entity transform to Identity (Undoable)"
            onClick={() => resetTransform(selectedEntity.id)}
          >
            <RotateCcw size={12} />
            <span>Reset</span>
          </button>
        </div>

        <details className="matrix-details">
          <summary>Current Model Matrix</summary>
          <pre className="matrix-pre mono">{formatMatrix4Text(selectedEntity.transform)}</pre>
          <button
            type="button"
            className="mini-btn"
            onClick={() => {
              void copyWithFeedback(formatMatrix4Text(selectedEntity.transform), 'the 4×4 matrix');
            }}
          >
            <Copy size={11} />
            <span>Copy 4×4</span>
          </button>
        </details>
      </CollapsibleSection>
    );
  };

  const renderQuickPanelsCard = () => (
    <CollapsibleSection title="Tools & Histogram" defaultOpen storageKey="insp-quick-panels">
      <div className="tool-grid-2">
        <button
          type="button"
          className="ui-btn sm"
          title="Open Interactive Tools (Annotations, CSV Export, Repeat Slice)"
          onClick={() => openToolsTab('measure')}
        >
          <Wrench size={12} />
          <span>Tools</span>
        </button>
        <button
          type="button"
          className="ui-btn sm"
          title="Open Scalar Histogram & Range Filter"
          onClick={() => focusDockPanel('scalarHistogram')}
        >
          <BarChart3 size={12} />
          <span>Histogram</span>
        </button>
      </div>
    </CollapsibleSection>
  );

  if (isMulti) {
    const cloudCnt = selectedIds.filter((id) => entities[id]?.kind === 'pointcloud').length;
    const meshCnt = selectedIds.filter((id) => entities[id]?.kind === 'mesh').length;
    return (
      <div ref={scrollRef} className="panel-body inspector-scroll" data-pinned-panel="true">
        <div className="insp-entity-card">
          <div className="insp-entity-icon">
            <Layers size={16} />
          </div>
          <div className="insp-entity-meta">
            <div className="insp-entity-name">{selectedIds.length} Entities Selected</div>
            <div className="insp-entity-type">
              {cloudCnt} clouds · {meshCnt} meshes
            </div>
          </div>
          <button
            type="button"
            className="ui-icon-btn"
            title="Focus Camera (F)"
            onClick={fitCameraToSelectionOrAll}
          >
            <Focus size={14} />
          </button>
        </div>

        <CollapsibleSection title="Batch Actions" defaultOpen>
          <div className="tool-grid-2">
            <button
              type="button"
              className="ui-btn sm"
              onClick={() => createGroup('Group', selectedIds)}
            >
              Group Selected
            </button>
            <button
              type="button"
              className="ui-btn primary sm"
              disabled={cloudCnt < 2}
              onClick={() => void mergeSelectedCloudsAction()}
            >
              Merge Clouds
            </button>
            <button
              type="button"
              className="ui-btn sm"
              onClick={() => selectWorkbench('compare')}
            >
              Align &amp; Compare
            </button>
            <button
              type="button"
              className="ui-btn sm"
              onClick={fitCameraToSelectionOrAll}
            >
              Fit Camera
            </button>
          </div>
        </CollapsibleSection>

        {renderQuickPanelsCard()}
        {renderGlobalRendererCard()}
      </div>
    );
  }

  if (!selectedEntity) {
    return (
      <div ref={scrollRef} className="panel-body inspector-scroll" data-pinned-panel="true">
        <EmptyState
          icon={<PointCloudIcon size={18} />}
          title="No Entity Selected"
          description="Select a point cloud, mesh, or polyline layer in the DB Tree to inspect properties, display, and transforms."
        />
        {renderQuickPanelsCard()}
        {renderGlobalRendererCard()}
      </div>
    );
  }

  const headerIcon =
    selectedEntity.kind === 'pointcloud' ? (
      <PointCloudIcon size={16} />
    ) : selectedEntity.kind === 'mesh' ? (
      <MeshTriangleIcon size={16} />
    ) : selectedEntity.kind === 'polylines' ? (
      <PolylineIcon size={16} />
    ) : (
      <Folder size={15} />
    );

  const kindLabel =
    selectedEntity.kind === 'pointcloud'
      ? 'Point Cloud'
      : selectedEntity.kind === 'mesh'
        ? 'Triangle Mesh'
        : selectedEntity.kind === 'polylines'
          ? 'Vector Polylines'
          : 'Scene Group';

  return (
    <div ref={scrollRef} className="panel-body inspector-scroll" data-pinned-panel="true">
      <div className="insp-entity-card">
        <div className="insp-entity-icon">{headerIcon}</div>
        <div className="insp-entity-meta">
          <div className="insp-entity-name" title={selectedEntity.name}>
            {selectedEntity.name}
          </div>
          <div className="insp-entity-type">{kindLabel}</div>
        </div>
        <div className="insp-entity-actions">
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 24, height: 24 }}
            title="Fit Camera (F)"
            onClick={fitCameraToSelectionOrAll}
          >
            <Focus size={13} />
          </button>
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 24, height: 24 }}
            title="Transform Modal (Ctrl+T)"
            onClick={() => setTransformModalOpen(true)}
          >
            <Move size={13} />
          </button>
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 24, height: 24 }}
            title={selectedEntity.visible ? 'Hide (H)' : 'Show (H)'}
            onClick={() => toggleVisibility(selectedEntity.id)}
          >
            {selectedEntity.visible ? <Eye size={13} /> : <EyeOff size={13} />}
          </button>
        </div>
      </div>

      {isLost && (
        <div className="insp-verifying-banner insp-lost-banner">
          <span>
            The processing engine crashed and this item&apos;s points went with it. You can look at it, but not edit, measure or save it.
            {lostReopen ? '' : ' No file holds it: delete it or make it again.'}
          </span>
          {lostReopen && (
            <button type="button" className="ui-btn sm" onClick={() => void reopenLostAction([selectedEntity.id])}>
              {reopenLabel(lostReopen)}
            </button>
          )}
        </div>
      )}

      {isVerifying && (
        <div className="insp-verifying-banner">
          <Loader2 size={14} className="spin" style={{ flexShrink: 0, marginTop: 1 }} />
          <span>
            Verifying <code>.cnori</code> checksums in background. 3D viewing &amp; navigation are live; edit operators unlock automatically once verified.
          </span>
        </div>
      )}

      {isCloud && selectedEntity.octreeMeta && (
        <>
          <CollapsibleSection title="Properties & Spatial" defaultOpen>
            <div className="insp-stat-grid">
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Points</span>
                <span className="insp-stat-value" title={`${selectedEntity.octreeMeta.totalPoints.toLocaleString()} points`}>
                  {selectedEntity.octreeMeta.totalPoints.toLocaleString()}
                </span>
              </div>
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Octree Nodes</span>
                <span className="insp-stat-value">
                  {selectedEntity.octreeMeta.nodeCount.toLocaleString()}
                </span>
              </div>
            </div>

            {/* 11.0: real (file / map) coordinates, i.e. local + Global Shift, as a surveyor reads them. */}
            <table className="extent-table">
              <thead>
                <tr>
                  <th aria-label="Axis">{currentUnit()}</th>
                  <th>Min</th>
                  <th>Max</th>
                  <th>Size</th>
                </tr>
              </thead>
              <tbody className="mono">
                {(['X', 'Y', 'Z'] as const).map((axis, i) => {
                  const b = selectedEntity.octreeMeta!.localBounds;
                  const sh = selectedEntity.octreeMeta!.globalShift[i];
                  const lo = axis === 'X' ? b.minX : axis === 'Y' ? b.minY : b.minZ;
                  const hi = axis === 'X' ? b.maxX : axis === 'Y' ? b.maxY : b.maxZ;
                  return (
                    <tr key={axis}>
                      <td className={`axis-${axis.toLowerCase()}`}>{axis}</td>
                      <td>{(lo + sh).toFixed(2)}</td>
                      <td>{(hi + sh).toFixed(2)}</td>
                      <td title={`${(hi - lo).toFixed(3)} ${currentUnit()}`}>{(hi - lo).toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <div className="kv-grid prop-table">
              <span className="kv-key">Backing</span>
              <span className="kv-val">
                {selectedEntity.octreeMeta.isMmapBacked ? 'OS mmap (.cnori)' : 'Native SoA RAM'}
              </span>
              {selectedEntity.cloudSummary && (
                <>
                  <span className="kv-key">Native RAM</span>
                  <span className="kv-val mono">
                    {formatBytes(selectedEntity.cloudSummary.memoryBytes)}
                  </span>
                </>
              )}
              {selectedEntity.cloudSummary && selectedEntity.cloudSummary.scalarFieldNames.length > 0 && (
                <>
                  <span className="kv-key">Scalar Fields</span>
                  <span className="kv-val mono truncate" title={selectedEntity.cloudSummary.scalarFieldNames.join(', ')}>
                    {selectedEntity.cloudSummary.scalarFieldNames.join(', ')}
                  </span>
                </>
              )}
              {selectedEntity.cloudSummary &&
                // 11.0 review U-08: an unorganized PCD (width x 1) is not a scan grid.
                selectedEntity.cloudSummary.gridCols > 1 &&
                selectedEntity.cloudSummary.gridRows > 1 && (
                  <>
                    <span className="kv-key">Scan Grid</span>
                    <span className="kv-val mono">
                      {selectedEntity.cloudSummary.gridCols} × {selectedEntity.cloudSummary.gridRows}
                    </span>
                  </>
                )}
              {selectedEntity.cloudSummary?.crsWkt && (
                <>
                  <span className="kv-key">CRS WKT</span>
                  <span className="kv-val truncate" title={selectedEntity.cloudSummary.crsWkt}>
                    {selectedEntity.cloudSummary.crsWkt}
                  </span>
                </>
              )}
            </div>

            <div className="insp-shift-chip">
              <span className="mono" style={{ overflowWrap: 'anywhere', minWidth: 0 }} title="Double-precision Global Shift">
                Shift [{selectedEntity.octreeMeta.globalShift.map(fmtShift).join(', ')}]
              </span>
              <button
                type="button"
                className="mini-btn"
                style={{ padding: '2px 5px' }}
                title="Copy Global Shift"
                onClick={() => copyShift(selectedEntity.octreeMeta!.globalShift)}
              >
                {copiedShift ? <Check size={11} /> : <Copy size={11} />}
              </button>
            </div>
          </CollapsibleSection>

          <CollapsibleSection
            title="Display & Color"
            badge="0 ms GPU"
            defaultOpen
          >
            <SegmentedControl
              fullWidth
              accentActive
              value={selectedEntity.display.colorMode}
              options={[
                { value: 'auto', label: 'Auto' },
                { value: 'rgb', label: 'RGB', disabled: !selectedEntity.octreeMeta.hasRgb },
                { value: 'elevation', label: 'Z' },
                { value: 'scalar', label: 'SF' },
                { value: 'uniform', label: 'Solid' },
              ]}
              onChange={(colorMode) =>
                updateCloudDisplay(selectedEntity.id, colorModePatch(selectedEntity, colorMode as ColorDisplayMode), true)
              }
            />

            {/* 11.0 review U-01: choose the scalar field the cloud is coloured by (CloudCompare's
                active scalar field). A field the display tiles do not carry rebuilds them. */}
            <div className="ctrl-row">
              <label htmlFor="sf-picker">Scalar Field</label>
              <select
                id="sf-picker"
                className="compact-select"
                aria-label="Scalar field shown on the cloud"
                value={displayedHistogramField(selectedEntity) ?? ''}
                onChange={(e) => {
                  if (e.target.value) void showScalarFieldAction(selectedEntity.id, e.target.value);
                }}
              >
                <option value="">
                  {`Hidden (${carriedScalarField(selectedEntity.octreeMeta)})`}
                </option>
                {showableScalarFields(selectedEntity.cloudSummary).map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>

            {selectedEntity.display.colorMode === 'uniform' ? (
              <div className="ctrl-row" style={{ marginBottom: 0 }}>
                <label>Uniform Color</label>
                <input
                  type="color"
                  value={rgbTupleToHex(selectedEntity.display.uniformColor)}
                  onChange={(e) =>
                    updateCloudDisplay(selectedEntity.id, {
                      uniformColor: hexToRgbTuple(e.target.value),
                    })
                  }
                />
              </div>
            ) : rampInUse ? (
              <ColorRampPicker
                value={selectedEntity.display.colorRamp}
                onChange={(colorRamp: ColorRampId) =>
                  updateCloudDisplay(selectedEntity.id, { colorRamp }, true)
                }
              />
            ) : null}

            {rampInUse && (
              <div className="tool-grid-2">
                {/* 11.0 review U-10.4: Z limits read in global coordinates, like the bounds above. */}
                <NumberScrubber
                  label="Min"
                  value={selectedEntity.display.scalarDisplayMin + rampOffset}
                  step={0.1}
                  precision={2}
                  onChange={(v) => updateCloudDisplay(selectedEntity.id, { scalarDisplayMin: v - rampOffset })}
                />
                <NumberScrubber
                  label="Max"
                  value={selectedEntity.display.scalarDisplayMax + rampOffset}
                  step={0.1}
                  precision={2}
                  onChange={(v) => updateCloudDisplay(selectedEntity.id, { scalarDisplayMax: v - rampOffset })}
                />
              </div>
            )}

            <button
              type="button"
              className="ui-btn sm full"
              onClick={() => focusDockPanel('scalarHistogram')}
            >
              <BarChart3 size={12} />
              <span>Open Scalar Histogram &amp; Otsu Filter</span>
            </button>
          </CollapsibleSection>

          {selectedEntity.labels.length > 0 && (
            <CollapsibleSection
              title="Control Targets"
              badge={selectedEntity.labels.length}
              defaultOpen={false}
            >
              <div className="labels-table-wrap">
                <table className="labels-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>X</th>
                      <th>Y</th>
                      <th>Z</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedEntity.labels.slice(0, 30).map((pt, idx) => (
                      <tr key={`${pt.label}-${idx}`}>
                        <td className="mono">{pt.label}</td>
                        <td className="mono">{pt.x.toFixed(3)}</td>
                        <td className="mono">{pt.y.toFixed(3)}</td>
                        <td className="mono">{pt.z.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CollapsibleSection>
          )}

          {renderTransformCard()}

          <CollapsibleSection title="Save / Export" defaultOpen storageKey="insp-cloud-save">
            <div className="tool-grid-2">
              <button
                type="button"
                className="ui-btn sm primary"
                disabled={selectedEntity.cloudId === null}
                onClick={() => void saveSelectedAction()}
                title="LAS/LAZ, E57, PLY, XYZ or PCD (Ctrl+S)"
              >
                <Download size={12} />
                <span>Save As…</span>
              </button>
              <button
                type="button"
                className="ui-btn sm"
                onClick={() => void saveSelectedCnoriAction()}
                title={`Fast-reopen cache for ${APP_NAME} only; other programs cannot open it`}
              >
                <Save size={12} />
                <span>Fast Cache (.{CACHE_EXT})</span>
              </button>
            </div>
          </CollapsibleSection>
        </>
      )}

      {isMesh && selectedEntity.meshSummary && (
        <>
          <CollapsibleSection title="Mesh Overview" defaultOpen>
            <div className="insp-stat-grid">
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Triangles</span>
                <span className="insp-stat-value">
                  {formatCompact(selectedEntity.meshSummary.triangleCount)}
                </span>
              </div>
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Vertices</span>
                <span className="insp-stat-value">
                  {formatCompact(selectedEntity.meshSummary.vertexCount)}
                </span>
              </div>
            </div>
            <div className="kv-grid">
              <span className="kv-key">Surface Area</span>
              <span className="kv-val mono">
                {selectedEntity.meshSummary.surfaceArea.toFixed(2)} {unit}²
              </span>
              <span className="kv-key">Signed Volume</span>
              <span className="kv-val mono">
                {selectedEntity.meshSummary.signedVolume.toFixed(2)} {unit}³
              </span>
            </div>
            <div className="insp-shift-chip">
              <span className="mono truncate">
                Shift [{selectedEntity.meshSummary.globalShift.map(fmtShift).join(', ')}]
              </span>
              <button
                type="button"
                className="mini-btn"
                style={{ padding: '2px 5px' }}
                onClick={() => copyShift(selectedEntity.meshSummary!.globalShift)}
              >
                {copiedShift ? <Check size={11} /> : <Copy size={11} />}
              </button>
            </div>
          </CollapsibleSection>

          <CollapsibleSection title="Mesh Shading" defaultOpen>
            <SegmentedControl
              fullWidth
              accentActive
              value={selectedEntity.meshDisplay?.shadingMode ?? 'pbr'}
              options={[
                { value: 'pbr', label: 'PBR' },
                { value: 'matcap', label: 'MatCap' },
                { value: 'flat', label: 'Flat' },
                { value: 'smooth', label: 'Smooth' },
                { value: 'scalar', label: 'SF' },
              ]}
              onChange={(shadingMode: MeshShadingMode) =>
                updateMeshDisplay(selectedEntity.id, { shadingMode })
              }
            />
            <ToggleSwitch
              label="Wireframe Overlay"
              checked={selectedEntity.meshDisplay?.wireframe ?? false}
              onChange={(wireframe) => updateMeshDisplay(selectedEntity.id, { wireframe })}
            />
            {(selectedEntity.meshDisplay?.shadingMode ?? 'pbr') === 'scalar' ? (
              <ColorRampPicker
                value={selectedEntity.meshDisplay?.colorRamp ?? 'turbo'}
                onChange={(colorRamp) => updateMeshDisplay(selectedEntity.id, { colorRamp })}
              />
            ) : (
              <div className="ctrl-row" style={{ marginBottom: 0 }}>
                <label>Base Color</label>
                <input
                  type="color"
                  value={rgbTupleToHex(selectedEntity.meshDisplay?.uniformColor ?? [0.85, 0.9, 0.96])}
                  onChange={(e) =>
                    updateMeshDisplay(selectedEntity.id, {
                      uniformColor: hexToRgbTuple(e.target.value),
                    })
                  }
                />
              </div>
            )}
          </CollapsibleSection>

          {renderTransformCard()}

          <CollapsibleSection title="Export Mesh" defaultOpen={false}>
            <button
              type="button"
              className="ui-btn primary sm full"
              onClick={() => void exportSelectedMeshAction(selectedEntity.id)}
            >
              <Download size={12} />
              <span>Export GLB / OBJ / STL / PLY…</span>
            </button>
          </CollapsibleSection>
        </>
      )}

      {isPolylines && selectedEntity.vectorData && (
        <>
          <CollapsibleSection title="Vector Overview" defaultOpen>
            <div className="insp-stat-grid">
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Polylines</span>
                <span className="insp-stat-value">
                  {selectedEntity.vectorData.polylineCount.toLocaleString()}
                </span>
              </div>
              <div className="insp-stat-tile">
                <span className="insp-stat-label">Vertices</span>
                <span className="insp-stat-value">
                  {selectedEntity.vectorData.vertexCount.toLocaleString()}
                </span>
              </div>
            </div>
            <div className="kv-grid">
              <span className="kv-key">Layers</span>
              <span className="kv-val truncate">
                {selectedEntity.vectorData.layers.join(', ') || '(none)'}
              </span>
              <span className="kv-key">CRS</span>
              <span className="kv-val">
                {selectedEntity.vectorData.crsWkt ? 'WKT (from .prj)' : 'none'}
              </span>
            </div>
            <div className="insp-shift-chip">
              <span className="mono truncate">
                Shift [{selectedEntity.vectorData.globalShift.map(fmtShift).join(', ')}]
              </span>
              <button
                type="button"
                className="mini-btn"
                style={{ padding: '2px 5px' }}
                onClick={() => copyShift(selectedEntity.vectorData!.globalShift)}
              >
                {copiedShift ? <Check size={11} /> : <Copy size={11} />}
              </button>
            </div>
          </CollapsibleSection>
          {renderTransformCard()}
        </>
      )}

      {selectedEntity.kind === 'group' && (
        <CollapsibleSection title="Group Overview" defaultOpen>
          <div className="kv-grid">
            <span className="kv-key">Visible</span>
            <span className="kv-val">{selectedEntity.visible ? 'Yes' : 'No'}</span>
            <span className="kv-key">Children</span>
            <span className="kv-val mono">
              {Object.values(entities).filter((e) => e.parentId === selectedEntity.id).length}
            </span>
          </div>
        </CollapsibleSection>
      )}

      {renderQuickPanelsCard()}
      {renderGlobalRendererCard()}
    </div>
  );
};
