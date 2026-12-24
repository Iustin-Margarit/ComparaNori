import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BarChart3, Columns2, Crop, Eye, EyeOff, RotateCcw, Sparkles } from 'lucide-react';
import type { CloudDisplaySettings, ColorRampId } from '@shared/ipc';
import { entityGlobalShift, useSceneStore } from '@ui/stores/sceneStore';
import { resolveActiveCloudTarget } from '@ui/stores/activeTarget';
import { useLostItemsStore } from '@ui/stores/lostItems';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { filterEntityByScalarAction, showScalarFieldAction } from '@ui/actions/workspaceActions';
import { EmptyState, NumberScrubber, SliderField, ToggleSwitch } from '@ui/components/ui';
import {
  displayModeForField,
  histogramFor,
  initialHistogramField,
  resolveHistogramRange,
  type KeyedHistogram,
  type LocalRange,
} from './histogramBinding';

function sampleRampCss(t: number, ramp: ColorRampId): string {
  const u = Math.max(0, Math.min(1, t));
  if (ramp === 'grayscale') {
    const g = Math.round(u * 255);
    return `rgb(${g},${g},${g})`;
  }
  if (ramp === 'viridis') {
    const stops = [
      [68, 1, 84],
      [59, 82, 139],
      [33, 145, 140],
      [94, 201, 98],
      [253, 231, 37],
    ];
    const scaled = u * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - i;
    const c = [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  if (ramp === 'turbo') {
    const stops = [
      [48, 18, 59],
      [70, 107, 227],
      [40, 187, 236],
      [162, 252, 60],
      [251, 128, 34],
      [122, 4, 3],
    ];
    const scaled = u * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - i;
    const c = [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  // bgyr
  const stops = [
    [0, 60, 255],
    [0, 220, 255],
    [0, 225, 80],
    [255, 230, 0],
    [255, 45, 45],
  ];
  const scaled = u * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const c = [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export const ScalarHistogramPanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const updateCloudDisplay = useSceneStore((s) => s.updateCloudDisplay);
  const log = useSceneStore((s) => s.log);
  const theme = useUiPrefsStore((s) => s.theme);
  const accent = useUiPrefsStore((s) => (s.accent === 'custom' ? s.customAccent : s.accent));

  // 10.12 P1-2: same selection-only target rule as every other operator panel (octree-only
  // `.cnori` clouds may still use the live GPU sliders; Extract / Split need native data).
  const lostIds = useLostItemsStore((s) => s.ids);
  const target = useMemo(
    () => resolveActiveCloudTarget(entities, selectedIds, { allowOctreeOnly: true }),
    [entities, selectedIds, lostIds]
  );
  const selectedCloud = target.entity && target.entity.octreeMeta ? target.entity : null;
  const isHidden = target.status === 'hidden';

  const availableFields = useMemo(() => {
    const fields: string[] = [];
    if (selectedCloud?.cloudSummary?.hasIntensity || selectedCloud?.octreeMeta?.hasIntensity) fields.push('Intensity');
    if (selectedCloud?.cloudSummary?.scalarFieldNames) {
      for (const f of selectedCloud.cloudSummary.scalarFieldNames) {
        if (!fields.includes(f)) fields.push(f);
      }
    }
    if (!fields.includes('Z')) fields.push('Z');
    return fields;
  }, [selectedCloud]);

  // 10.12 P1-1: the field belongs to the cloud it was chosen for. A newly selected cloud opens on
  // the field its GPU display shows, so the sliders never carry another field's range.
  const [fieldChoice, setFieldChoice] = useState<{ entityId: string; field: string } | null>(null);
  const activeField =
    selectedCloud && fieldChoice && fieldChoice.entityId === selectedCloud.id && availableFields.includes(fieldChoice.field)
      ? fieldChoice.field
      : selectedCloud
        ? initialHistogramField(selectedCloud, availableFields)
        : 'Z';

  const [keyedHist, setKeyedHist] = useState<KeyedHistogram | null>(null);
  const [localRange, setLocalRange] = useState<LocalRange | null>(null);
  const [loading, setLoading] = useState(false);
  const [busyFilter, setBusyFilter] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Fetch C++20 SIMD histogram when the cloud, its data (an edit, undo or redo) or the field changes
  const version = selectedCloud?.cloudSummary?.version ?? 0;
  useEffect(() => {
    if (!selectedCloud || selectedCloud.cloudId === null) return;
    const entityId = selectedCloud.id;
    const cloudId = selectedCloud.cloudId;
    const field = activeField;
    let cancelled = false;
    setLoading(true);
    window.cnori
      .computeScalarHistogram(cloudId, field, 128)
      .then((result) => {
        if (!cancelled) setKeyedHist({ entityId, cloudId, version, field, result });
      })
      .catch((err) => {
        if (!cancelled) {
          setKeyedHist(null);
          log('warn', `Histogram unavailable: ${err instanceof Error ? err.message : String(err)}`);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCloud?.id, selectedCloud?.cloudId, version, activeField, log]);

  const hist = selectedCloud ? histogramFor(keyedHist, selectedCloud.id, selectedCloud.cloudId, version, activeField) : null;
  const rangeState = selectedCloud
    ? resolveHistogramRange(selectedCloud, activeField, hist, localRange)
    : { linked: false, bounds: null, range: null };
  const { linked } = rangeState;
  const rangeMin = rangeState.bounds?.min ?? 0;
  const rangeMax = rangeState.bounds?.max ?? 1;
  const span = Math.max(rangeMax - rangeMin, 1e-6);
  // BL-147: heights read as in the file, like Min / Max in Properties; everything else here is local.
  const off = activeField === 'Z' && selectedCloud ? (entityGlobalShift(selectedCloud)?.[2] ?? 0) : 0;
  const curMin = rangeState.range?.min ?? rangeMin;
  const curMax = rangeState.range?.max ?? rangeMax;
  const rangeKnown = rangeState.range !== null && rangeState.bounds !== null;
  const ramp = selectedCloud?.display.colorRamp ?? 'bgyr';

  const setRange = (min: number, max: number, recordUndo = false) => {
    if (!selectedCloud) return;
    if (linked) {
      updateCloudDisplay(selectedCloud.id, { scalarDisplayMin: min, scalarDisplayMax: max }, recordUndo);
    } else {
      setLocalRange({ entityId: selectedCloud.id, field: activeField, min, max });
    }
  };

  const handleFieldChange = (field: string) => {
    if (!selectedCloud) return;
    setFieldChoice({ entityId: selectedCloud.id, field });
    setLocalRange(null);
    // Show the chosen field on the GPU when it can, so the range filter previews live.
    const mode = displayModeForField(field, selectedCloud);
    if (mode && selectedCloud.display.colorMode !== mode) {
      const b = selectedCloud.octreeMeta?.localBounds;
      const meta = selectedCloud.octreeMeta;
      const lo = mode === 'elevation' ? (b?.valid ? b.minZ : 0) : (meta?.scalarMin ?? 0);
      const hiRaw = mode === 'elevation' ? (b?.valid ? b.maxZ : 1) : (meta?.scalarMax ?? 1);
      updateCloudDisplay(
        selectedCloud.id,
        { colorMode: mode, scalarDisplayMin: lo, scalarDisplayMax: hiRaw > lo ? hiRaw : lo + 1 },
        true
      );
    }
  };

  // 11.0 review U-05: one click previews the range: show the field on the cloud first (the
  // panel's current range carries over to the display in one undo step), then hide outside it.
  const toggleHideOutside = async (hide: boolean) => {
    if (!selectedCloud) return;
    if (!linked && hide) {
      const keep = rangeState.range;
      const patch: Partial<CloudDisplaySettings> = { hideOutsideScalarRange: true };
      if (keep) {
        patch.scalarDisplayMin = keep.min;
        patch.scalarDisplayMax = keep.max;
      }
      if (!(await showScalarFieldAction(selectedCloud.id, activeField, patch))) return;
      setLocalRange(null);
      return;
    }
    updateCloudDisplay(selectedCloud.id, { hideOutsideScalarRange: hide }, true);
  };

  // Render interactive colored histogram onto HTML5 canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !hist || hist.bins.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const css = getComputedStyle(document.documentElement);
    const chartBg = css.getPropertyValue('--chart-bg').trim() || '#0e1116';
    const accentCol = css.getPropertyValue('--accent').trim() || '#38bdf8';
    const accentSoft = css.getPropertyValue('--accent-soft').trim() || 'rgba(56, 189, 248, 0.14)';
    const warnCol = css.getPropertyValue('--warn').trim() || '#fbbf24';
    const mutedBar = css.getPropertyValue('--border-strong').trim() || '#374152';

    ctx.fillStyle = chartBg;
    ctx.fillRect(0, 0, w, h);
    const maxBin = Math.max(...hist.bins, 1);
    const barW = w / hist.bins.length;
    const normMin = (curMin - rangeMin) / span;
    const normMax = (curMax - rangeMin) / span;

    // Highlight active window
    const x0 = Math.max(0, Math.min(w, normMin * w));
    const x1 = Math.max(0, Math.min(w, normMax * w));
    ctx.fillStyle = accentSoft;
    ctx.fillRect(x0, 0, Math.max(0, x1 - x0), h);

    for (let i = 0; i < hist.bins.length; ++i) {
      const count = hist.bins[i];
      if (count <= 0) continue;
      // Mild sqrt compression so small peaks remain clearly visible
      const frac = Math.sqrt(count / maxBin);
      const bh = Math.max(1, frac * (h - 10));
      const t = (i + 0.5) / hist.bins.length;
      const inRange = t >= normMin && t <= normMax;
      ctx.fillStyle = inRange
        ? sampleRampCss((t - normMin) / Math.max(normMax - normMin, 1e-4), ramp)
        : mutedBar;
      ctx.fillRect(i * barW, h - bh, Math.max(1, barW - 0.5), bh);
    }

    // Otsu bimodal threshold dashed marker
    if (hist.otsuThreshold >= rangeMin && hist.otsuThreshold <= rangeMax) {
      const ox = ((hist.otsuThreshold - rangeMin) / span) * w;
      ctx.strokeStyle = warnCol;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ox, 0);
      ctx.lineTo(ox, h);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Min / Max handle lines
    ctx.strokeStyle = accentCol;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, 0);
    ctx.lineTo(x0, h);
    ctx.moveTo(x1, 0);
    ctx.lineTo(x1, h);
    ctx.stroke();
  }, [hist, curMin, curMax, rangeMin, rangeMax, span, ramp, theme, accent]);

  const handleApplyOtsu = () => {
    if (!selectedCloud || !hist) return;
    if (linked) {
      updateCloudDisplay(
        selectedCloud.id,
        { scalarDisplayMin: hist.otsuThreshold, scalarDisplayMax: hist.max, hideOutsideScalarRange: true },
        true
      );
    } else {
      setRange(hist.otsuThreshold, hist.max);
    }
    log(
      'ok',
      `Auto-Otsu threshold applied on ${selectedCloud.name} (${activeField} >= ${(hist.otsuThreshold + off).toFixed(4)})`
    );
  };

  const handleResetRange = () => {
    if (!selectedCloud) return;
    if (linked) {
      updateCloudDisplay(
        selectedCloud.id,
        { scalarDisplayMin: rangeMin, scalarDisplayMax: rangeMax, hideOutsideScalarRange: false },
        true
      );
    } else {
      setLocalRange(null);
    }
  };

  const canExtract =
    target.canRun && selectedCloud !== null && selectedCloud.cloudId !== null && rangeKnown && !busyFilter;

  const handleFilter = async (splitOutside: boolean) => {
    if (!selectedCloud || !canExtract) return;
    setBusyFilter(true);
    try {
      // Field and range are the ones on screen: both belong to `activeField` (10.12 P1-1).
      await filterEntityByScalarAction(selectedCloud.id, activeField, curMin, curMax, splitOutside);
    } finally {
      setBusyFilter(false);
    }
  };

  return (
    <div className="panel-body inspector-scroll">
      {!selectedCloud ? (
        <EmptyState
          icon={<BarChart3 size={18} />}
          title="No Point Cloud Selected"
          description="Select a point cloud to inspect its SIMD scalar histogram, Auto-Otsu bimodal split, and 0 ms GPU range filter."
        />
      ) : (
        <>
          {isHidden && (
            <div className="hist-hidden-hint" role="status">
              <span className="hist-hidden-hint-text">
                <EyeOff size={12} style={{ flexShrink: 0 }} />
                <span>{target.reason}</span>
              </span>
              <button
                type="button"
                className="wb-show-btn"
                onClick={() => useSceneStore.getState().showEntity(selectedCloud.id)}
                title="Show this cloud in the viewport"
              >
                <Eye size={11} />
                <span>Show</span>
              </button>
            </div>
          )}
          <div className="section-card">
            <div className="ctrl-row" style={{ marginBottom: 0 }}>
              <label>Scalar Field</label>
              <select value={activeField} onChange={(e) => handleFieldChange(e.target.value)}>
                {availableFields.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>

            {selectedCloud.cloudId === null ? (
              <div className="empty-hint">
                This cloud was opened directly from an out-of-core `.cnori` cache. Live GPU min/max sliders still work below.
              </div>
            ) : (
              <div className="hist-canvas-wrap">
                <canvas ref={canvasRef} width={320} height={135} className="hist-canvas" />
                {loading && <div className="hist-loading">Computing SIMD Histogram…</div>}
              </div>
            )}

            {hist && (
              <div className="kv-grid">
                <span className="kv-key">Min / Max</span>
                <span className="kv-val mono">
                  {(hist.min + off).toFixed(3)} / {(hist.max + off).toFixed(3)}
                </span>
                <span className="kv-key">Mean ± σ</span>
                <span className="kv-val mono">
                  {(hist.mean + off).toFixed(3)} ± {hist.stdDev.toFixed(3)}
                </span>
                <span className="kv-key">Otsu Split</span>
                <span className="kv-val mono" style={{ color: 'var(--warn)' }}>
                  {(hist.otsuThreshold + off).toFixed(4)}
                </span>
              </div>
            )}
          </div>

          <div className="section-card">
            <div className="section-title">Interactive Range Filter (0 ms GPU)</div>

            <div className="tool-grid-2" style={{ marginBottom: 4 }}>
              <NumberScrubber
                label="Min"
                value={Math.max(rangeMin, Math.min(curMin, curMax)) + off}
                min={rangeMin + off}
                max={curMax + off}
                step={span / 250}
                precision={3}
                disabled={!rangeKnown}
                title="Drag or click to type exact minimum value"
                onChange={(v) => setRange(Math.min(v - off, curMax), curMax)}
              />
              <NumberScrubber
                label="Max"
                value={Math.min(rangeMax, Math.max(curMax, curMin)) + off}
                min={curMin + off}
                max={rangeMax + off}
                step={span / 250}
                precision={3}
                disabled={!rangeKnown}
                title="Drag or click to type exact maximum value"
                onChange={(v) => setRange(curMin, Math.max(v - off, curMin))}
              />
            </div>

            <SliderField
              label="Min"
              value={Math.max(rangeMin, Math.min(curMin, curMax)) + off}
              min={rangeMin + off}
              max={rangeMax + off}
              step={span / 250}
              precision={3}
              disabled={!rangeKnown}
              onChange={(v) => setRange(Math.min(v - off, curMax), curMax)}
            />

            <SliderField
              label="Max"
              value={Math.min(rangeMax, Math.max(curMax, curMin)) + off}
              min={rangeMin + off}
              max={rangeMax + off}
              step={span / 250}
              precision={3}
              disabled={!rangeKnown}
              onChange={(v) => setRange(curMin, Math.max(v - off, curMin))}
            />

            <ToggleSwitch
              label="Hide Outside Range"
              description={
                linked
                  ? 'Live 0 ms GPU culling'
                  : `Turning it on colours the cloud by ${activeField} so the range previews live`
              }
              checked={linked && selectedCloud.display.hideOutsideScalarRange}
              onChange={(hideOutsideScalarRange) => void toggleHideOutside(hideOutsideScalarRange)}
            />

            <div className="hist-actions">
              <button
                type="button"
                className="mini-btn accent"
                disabled={!hist}
                onClick={handleApplyOtsu}
                title="Auto-detect bimodal intensity valley"
              >
                <Sparkles size={12} />
                <span>Auto-Otsu</span>
              </button>
              <button type="button" className="mini-btn" onClick={handleResetRange}>
                <RotateCcw size={11} />
                <span>Reset Range</span>
              </button>
            </div>

            <div className="hist-actions">
              <button
                type="button"
                className="ui-btn primary sm"
                disabled={!canExtract}
                onClick={() => void handleFilter(false)}
              >
                <Crop size={12} />
                <span>Extract Inside</span>
              </button>
              <button
                type="button"
                className="ui-btn sm"
                disabled={!canExtract}
                onClick={() => void handleFilter(true)}
              >
                <Columns2 size={12} />
                <span>Split (In + Out)</span>
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
