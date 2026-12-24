import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Calculator,
  Compass,
  Filter,
  Layers,
  Play,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { GEOM_FEATURE_FLAGS, type CloudDnaReport } from '@shared/ipc';
import { currentUnit, shortLength, shortNumber } from '@shared/units';
import {
  analyzeCloudDnaAction,
  computeGeomFeaturesSelectedAction,
  estimateNormalsSelectedAction,
  evalSfCalcSelectedAction,
  extractComponentsSelectedAction,
  filterOutliersSelectedAction,
  regionGrowSelectedAction,
  subsampleSelectedAction,
} from '@ui/actions/workspaceActions';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useActiveCloudTarget } from '@ui/stores/activeTarget';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { CollapsibleSection, SegmentedControl, WorkbenchHeader, rangeFill } from '@ui/components/ui';

const FEATURE_ITEMS: Array<{ label: string; flag: number }> = [
  { label: 'Neighbors', flag: GEOM_FEATURE_FLAGS.NEIGHBOR_COUNT },
  { label: 'Surf Density', flag: GEOM_FEATURE_FLAGS.SURFACE_DENSITY },
  { label: 'Vol Density', flag: GEOM_FEATURE_FLAGS.VOLUME_DENSITY },
  { label: 'Roughness', flag: GEOM_FEATURE_FLAGS.ROUGHNESS },
  { label: 'Mean Curv', flag: GEOM_FEATURE_FLAGS.MEAN_CURVATURE },
  { label: 'Gauss Curv', flag: GEOM_FEATURE_FLAGS.GAUSSIAN_CURVATURE },
  { label: 'EigenSum', flag: GEOM_FEATURE_FLAGS.EIGEN_SUM },
  { label: 'Omnivariance', flag: GEOM_FEATURE_FLAGS.OMNIVARIANCE },
  { label: 'Eigenentropy', flag: GEOM_FEATURE_FLAGS.EIGENENTROPY },
  { label: 'Anisotropy', flag: GEOM_FEATURE_FLAGS.ANISOTROPY },
  { label: 'Planarity', flag: GEOM_FEATURE_FLAGS.PLANARITY },
  { label: 'Linearity', flag: GEOM_FEATURE_FLAGS.LINEARITY },
  { label: 'PCA1', flag: GEOM_FEATURE_FLAGS.PCA1 },
  { label: 'PCA2', flag: GEOM_FEATURE_FLAGS.PCA2 },
  { label: 'Surf Var', flag: GEOM_FEATURE_FLAGS.SURFACE_VARIATION },
  { label: 'Sphericity', flag: GEOM_FEATURE_FLAGS.SPHERICITY },
  { label: 'Verticality', flag: GEOM_FEATURE_FLAGS.VERTICALITY },
];

/**
 * Number input that keeps the user's draft string while typing (e.g. clearing "0.05" to type
 * "0.001" never snaps back mid-keystroke) and syncs when external state (like Auto-Tune) changes.
 */
const DecimalInput: React.FC<{
  value: number;
  min?: number;
  max?: number;
  step?: number | 'any';
  className?: string;
  onChange: (next: number) => void;
}> = ({ value, min, max, step = 'any', className, onChange }) => {
  const [draft, setDraft] = useState(String(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) setDraft(String(value));
  }, [value, focused]);

  return (
    <input
      className={className}
      type="number"
      step={step}
      min={min}
      max={max}
      value={draft}
      onFocus={() => setFocused(true)}
      onChange={(e) => {
        const s = e.target.value;
        setDraft(s);
        const n = Number(s);
        if (s.trim() !== '' && Number.isFinite(n)) {
          if ((min === undefined || n >= min) && (max === undefined || n <= max)) {
            onChange(n);
          }
        }
      }}
      onBlur={() => {
        setFocused(false);
        const n = Number(draft);
        if (draft.trim() === '' || !Number.isFinite(n)) {
          setDraft(String(value));
          return;
        }
        let clamped = n;
        if (min !== undefined) clamped = Math.max(min, clamped);
        if (max !== undefined) clamped = Math.min(max, clamped);
        onChange(clamped);
        setDraft(String(clamped));
      }}
    />
  );
};

export const ProcessingPanel: React.FC = () => {
  const unit = useSceneStore((s) => s.lengthUnit);
  const tab = useUiPrefsStore((s) => s.processTab);
  const setTab = useUiPrefsStore((s) => s.setProcessTab);
  const [dna, setDna] = useState<CloudDnaReport | null>(null);
  const [dnaBusy, setDnaBusy] = useState(false);
  const [opBusy, setOpBusy] = useState(false);

  // 5.1 Subsampling state
  const [subMode, setSubMode] = useState<'random' | 'spatial' | 'octree'>('spatial');
  const [subTargetCount, setSubTargetCount] = useState(100_000);
  const [subMinDist, setSubMinDist] = useState(0.05);
  const [subOctreeLevel, setSubOctreeLevel] = useState(3);

  // 5.2 Outlier & Noise Filter state (defaults aligned with CloudCompare & Lab 2)
  const [filterMethod, setFilterMethod] = useState<'sor' | 'ror' | 'noise' | 'duplicates'>('sor');
  const [sorK, setSorK] = useState(6);
  const [sorSigma, setSorSigma] = useState(1.0);
  const [rorRadius, setRorRadius] = useState(0.25);
  const [rorMinNb, setRorMinNb] = useState(4);
  const [noiseUseKnn, setNoiseUseKnn] = useState(false);
  const [noiseK, setNoiseK] = useState(6);
  const [noiseRadius, setNoiseRadius] = useState(0.1);
  const [noiseMaxErr, setNoiseMaxErr] = useState(0.01);
  const [noiseRelative, setNoiseRelative] = useState(false);
  const [noiseRemoveIsolated, setNoiseRemoveIsolated] = useState(true);
  const [noiseQuadric, setNoiseQuadric] = useState(false);
  const [dupEps, setDupEps] = useState(0.001);
  const [splitOutliers, setSplitOutliers] = useState(false);

  // 5.3 Normals & 5.4 Geometric Features state
  const [normModel, setNormModel] = useState<'plane' | 'quadric' | 'triangulation'>('plane');
  const [normRadius, setNormRadius] = useState(0.35);
  const [normOrient, setNormOrient] = useState<'mst' | 'sensor' | '+z' | '-z' | '+x' | 'none'>('mst');
  const [normDipHsv, setNormDipHsv] = useState(false);
  const [gfRadius, setGfRadius] = useState(0.5);
  const [gfMask, setGfMask] = useState<number>(
    GEOM_FEATURE_FLAGS.ROUGHNESS |
      GEOM_FEATURE_FLAGS.PLANARITY |
      GEOM_FEATURE_FLAGS.LINEARITY |
      GEOM_FEATURE_FLAGS.VERTICALITY |
      GEOM_FEATURE_FLAGS.SURFACE_DENSITY
  );

  // 5.5 Components & Region Growing state
  const [ccVoxel, setCcVoxel] = useState(0.25);
  const [ccMinPts, setCcMinPts] = useState(50);
  const [ccSplit, setCcSplit] = useState(false);
  const [rgRadius, setRgRadius] = useState(0.35);
  const [rgThick, setRgThick] = useState(0.08);
  const [rgAngle, setRgAngle] = useState(15);
  const [rgMinPts, setRgMinPts] = useState(100);
  const [rgSplit, setRgSplit] = useState(false);

  // 5.6 SF Calculator state
  const [sfExpr, setSfExpr] = useState('sqrt(X^2 + Y^2)');
  const [sfOutName, setSfOutName] = useState('RadialDist');

  const target = useActiveCloudTarget();
  const subsampleTarget = useActiveCloudTarget({ allowOctreeOnly: subMode === 'octree' });
  const selectedCloud = target.entity;
  const runOp = async (fn: () => Promise<void>) => {
    if (opBusy) return;
    setOpBusy(true);
    try {
      await fn();
    } finally {
      setOpBusy(false);
    }
  };

  const applyDnaRecommendations = (r: CloudDnaReport) => {
    setSubMinDist(Number(r.recSubsampleMinDist.toFixed(4)));
    setSorK(r.recSorK);
    setSorSigma(Number(r.recSorSigma.toFixed(2)));
    setRorRadius(Number(r.recRorRadius.toFixed(4)));
    setRorMinNb(r.recRorMinNeighbors);
    setNoiseUseKnn(false);
    setNoiseRadius(Number(r.recNoiseRadius.toFixed(4)));
    setNoiseMaxErr(Number(r.recNoiseMaxError.toFixed(4)));
    setNoiseRelative(false);
    setNormRadius(Number(r.recNormalRadius.toFixed(4)));
    setGfRadius(Number((r.recNormalRadius * 1.4).toFixed(4)));
    setCcVoxel(Number(r.recCcVoxelSize.toFixed(4)));
    setRgRadius(Number(r.recNormalRadius.toFixed(4)));
    setRgThick(Number(r.recNoiseMaxError.toFixed(4)));
  };

  const handleAnalyzeDna = async () => {
    setDnaBusy(true);
    try {
      const report = await analyzeCloudDnaAction();
      if (report && report.ok) {
        setDna(report);
        applyDnaRecommendations(report);
      }
    } finally {
      setDnaBusy(false);
    }
  };

  return (
    <div className="panel-body inspector-scroll">
      <WorkbenchHeader
        targetKind="pointcloud"
        targetName={selectedCloud?.name}
        targetEntityId={selectedCloud?.id}
        status={target.status}
        targetMeta={
          selectedCloud?.octreeMeta
            ? `${selectedCloud.octreeMeta.totalPoints.toLocaleString()} pts`
            : undefined
        }
        rightAction={
          <button
            type="button"
            className="mini-btn accent"
            disabled={dnaBusy || opBusy || !target.canRun}
            onClick={() => void handleAnalyzeDna()}
            title={target.reason ?? 'Analyze Cloud DNA & Auto-Tune All Filter Parameters'}
          >
            <Sparkles size={11} />
            <span>{dnaBusy ? 'Analyzing…' : 'Auto-Tune'}</span>
          </button>
        }
      />

      {dna && dna.ok && (
        <section className="section-card">
          <div className="section-title">Cloud DNA Summary</div>
          <div className="kv-grid">
            <span className="kv-key">Spacing p50/p90</span>
            <span className="kv-val mono">
              {shortLength(dna.spacingP50)} / {shortLength(dna.spacingP90)}
            </span>
            <span className="kv-key">Density / Rough</span>
            <span className="kv-val mono">
              {shortNumber(dna.surfaceDensity)}/{currentUnit()}² · {shortLength(dna.medianRoughness)}
            </span>
          </div>
          {dna.warnings.length > 0 && (
            <div className="dna-warn-box">
              {dna.warnings.map((w, idx) => (
                <div key={idx} style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <AlertTriangle size={11} style={{ flexShrink: 0 }} />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      <div style={{ marginBottom: 8 }}>
        <SegmentedControl
          fullWidth
          accentActive
          value={tab}
          options={[
            { value: 'clean', label: 'Clean', icon: <Filter size={11} /> },
            { value: 'normals', label: 'Normals', icon: <Compass size={11} /> },
            { value: 'regions', label: 'Regions', icon: <Layers size={11} /> },
            { value: 'sfcalc', label: 'Scalar', icon: <Calculator size={11} />, title: 'Scalar Field Calculator' },
          ]}
          onChange={setTab}
        />
      </div>

      {tab === 'clean' && (
        <>
          <section className="section-card">
            <div className="section-title">Subsampling</div>
          <div className="ctrl-row">
            <label>Method</label>
            <select
              value={subMode}
              onChange={(e) => setSubMode(e.target.value as 'random' | 'spatial' | 'octree')}
            >
              <option value="spatial">Spatial Min-Distance</option>
              <option value="random">Random Target Count</option>
              <option value="octree">Octree Level (Instant)</option>
            </select>
          </div>
          {subMode === 'spatial' && (
            <div className="ctrl-row">
              <label>Min Spacing ({unit})</label>
              <input
                className="num-input"
                type="number"
                step={0.01}
                min={0.0001}
                value={subMinDist}
                onChange={(e) => setSubMinDist(Math.max(0.0001, Number(e.target.value) || 0.01))}
              />
            </div>
          )}
          {subMode === 'random' && (
            <div className="ctrl-row">
              <label>Target Points</label>
              <input
                className="num-input"
                type="number"
                step={10000}
                min={10}
                value={subTargetCount}
                onChange={(e) => setSubTargetCount(Math.max(10, Number(e.target.value) || 1000))}
              />
            </div>
          )}
          {subMode === 'octree' && (
            <div className="ctrl-row">
              <label>Max Octree Depth ({subOctreeLevel})</label>
              <input
                type="range"
                style={rangeFill(subOctreeLevel, 0, 8)}
                min={0}
                max={8}
                step={1}
                value={subOctreeLevel}
                onChange={(e) => setSubOctreeLevel(Number(e.target.value))}
              />
            </div>
          )}
          <button
            type="button"
            className="btn-primary"
            disabled={opBusy || !subsampleTarget.canRun}
            title={subsampleTarget.reason}
            onClick={() =>
              void runOp(() =>
                subsampleSelectedAction({
                  mode: subMode,
                  targetCount: subTargetCount,
                  minDistance: subMinDist,
                  maxLevel: subOctreeLevel,
                })
              )
            }
          >
            <SlidersHorizontal size={13} />
            <span>{opBusy ? 'Running…' : 'Run Subsampling'}</span>
          </button>
          </section>

          <section className="section-card">
            <div className="section-title">Outlier &amp; Noise Filtering</div>
          <div className="ctrl-row">
            <label>Filter</label>
            <select
              value={filterMethod}
              onChange={(e) => setFilterMethod(e.target.value as 'sor' | 'ror' | 'noise' | 'duplicates')}
            >
              <option value="sor">SOR (Statistical Outlier)</option>
              <option value="ror">ROR (Radius Outlier)</option>
              <option value="noise">Plane / Quadric Noise Filter</option>
              <option value="duplicates">Remove Duplicate Points</option>
            </select>
          </div>

          {filterMethod === 'sor' && (
            <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <label>
                Neighbors (k)
                <DecimalInput min={1} max={128} step={1} value={sorK} onChange={(v) => setSorK(Math.round(v))} />
              </label>
              <label>
                StdDev (nSigma)
                <DecimalInput step={0.1} min={0.01} value={sorSigma} onChange={setSorSigma} />
              </label>
            </div>
          )}

          {filterMethod === 'ror' && (
            <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <label>
                Radius ({unit})
                <DecimalInput step={0.05} min={0.001} value={rorRadius} onChange={setRorRadius} />
              </label>
              <label>
                Min Neighbors
                <DecimalInput min={1} step={1} value={rorMinNb} onChange={(v) => setRorMinNb(Math.round(v))} />
              </label>
            </div>
          )}

          {filterMethod === 'noise' && (
            <>
              <div className="ctrl-row">
                <label>Neighbors</label>
                <SegmentedControl
                  value={noiseUseKnn ? 'knn' : 'radius'}
                  options={[
                    { value: 'radius', label: 'Radius' },
                    { value: 'knn', label: 'kNN' },
                  ]}
                  onChange={(m) => setNoiseUseKnn(m === 'knn')}
                />
              </div>
              <div className="ctrl-row">
                <label>Max Error</label>
                <SegmentedControl
                  value={noiseRelative ? 'relative' : 'absolute'}
                  options={[
                    { value: 'absolute', label: 'Absolute' },
                    { value: 'relative', label: 'Relative' },
                  ]}
                  onChange={(m) => {
                    const rel = m === 'relative';
                    setNoiseRelative(rel);
                    if (rel && noiseMaxErr < 0.1) setNoiseMaxErr(1.0);
                    else if (!rel && noiseMaxErr >= 0.5) setNoiseMaxErr(0.01);
                  }}
                />
              </div>
              <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
                {noiseUseKnn ? (
                  <label>
                    Points (kNN)
                    <DecimalInput min={4} max={64} step={1} value={noiseK} onChange={(v) => setNoiseK(Math.round(v))} />
                  </label>
                ) : (
                  <label>
                    Radius ({unit})
                    <DecimalInput step={0.01} min={0.0001} value={noiseRadius} onChange={setNoiseRadius} />
                  </label>
                )}
                <label>
                  {noiseRelative ? 'Rel Sigma' : `Max Err (${unit})`}
                  <DecimalInput step={noiseRelative ? 0.1 : 0.001} min={0.00001} value={noiseMaxErr} onChange={setNoiseMaxErr} />
                </label>
              </div>
              <div className="ctrl-row" style={{ marginTop: 4 }}>
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={noiseRemoveIsolated}
                    onChange={(e) => setNoiseRemoveIsolated(e.target.checked)}
                  />
                  Remove isolated points
                </label>
              </div>
              <CollapsibleSection title="Advanced Options" defaultOpen={false}>
                <div className="ctrl-row">
                  <label className="checkbox-label">
                    <input type="checkbox" checked={noiseQuadric} onChange={(e) => setNoiseQuadric(e.target.checked)} />
                    Quadric Surface Fit
                  </label>
                </div>
              </CollapsibleSection>
            </>
          )}

          {filterMethod === 'duplicates' && (
            <div className="ctrl-row">
              <label>Tolerance ({unit})</label>
              <input
                className="num-input"
                type="number"
                step={0.0005}
                min={0.00001}
                value={dupEps}
                onChange={(e) => setDupEps(Number(e.target.value) || 0.001)}
              />
            </div>
          )}

          {filterMethod !== 'duplicates' && (
            <CollapsibleSection title="Output Options" defaultOpen={false}>
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={splitOutliers}
                  onChange={(e) => setSplitOutliers(e.target.checked)}
                />
                Also keep Removed Outliers cloud
              </label>
            </CollapsibleSection>
          )}

          <button
            type="button"
            className="btn-primary"
            style={{ marginTop: 4 }}
            disabled={opBusy || !target.canRun}
            title={target.reason}
            onClick={() =>
              void runOp(() =>
                filterOutliersSelectedAction({
                  method: filterMethod,
                  k: filterMethod === 'noise' ? noiseK : sorK,
                  nSigma: sorSigma,
                  radius: filterMethod === 'ror' ? rorRadius : noiseRadius,
                  minNeighbors: rorMinNb,
                  useKnn: filterMethod === 'noise' ? noiseUseKnn : undefined,
                  useQuadric: noiseQuadric,
                  relativeError: noiseRelative,
                  maxError: noiseMaxErr,
                  removeIsolated: filterMethod === 'noise' ? noiseRemoveIsolated : undefined,
                  epsilon: dupEps,
                  splitOutliers,
                })
              )
            }
          >
            <Filter size={13} />
            <span>{opBusy ? 'Running…' : `Run ${filterMethod.toUpperCase()} Filter`}</span>
          </button>
        </section>
        </>
      )}

      {tab === 'normals' && (
        <>
          <section className="section-card">
            <div className="section-title">Normals Estimation</div>
            <div className="ctrl-row">
              <label>Surface Model</label>
              <select
                value={normModel}
                onChange={(e) => setNormModel(e.target.value as 'plane' | 'quadric' | 'triangulation')}
              >
                <option value="plane">Local Plane (PCA)</option>
                <option value="quadric">Quadric Height Fit</option>
                <option value="triangulation">2D Tangent Triangulation</option>
              </select>
            </div>
            <div className="ctrl-row">
              <label>Radius ({unit})</label>
              <input
                className="num-input"
                type="number"
                step={0.05}
                min={0.005}
                value={normRadius}
                onChange={(e) => setNormRadius(Number(e.target.value) || 0.3)}
              />
            </div>
            <CollapsibleSection title="Advanced Orientation & Dip" defaultOpen={false}>
              <div className="ctrl-row">
                <label>Orientation</label>
                <select
                  value={normOrient}
                  onChange={(e) =>
                    setNormOrient(e.target.value as 'mst' | 'sensor' | '+z' | '-z' | '+x' | 'none')
                  }
                >
                  <option value="mst">Minimum Spanning Tree (MST)</option>
                  <option value="sensor">Scanner / Sensor Origin</option>
                  <option value="+z">Preferred Axis (+Z)</option>
                  <option value="-z">Preferred Axis (-Z)</option>
                  <option value="+x">Preferred Axis (+X)</option>
                  <option value="none">Unoriented</option>
                </select>
              </div>
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={normDipHsv}
                  onChange={(e) => setNormDipHsv(e.target.checked)}
                />
                Convert to Dip / DipDir SFs + HSV Colors
              </label>
            </CollapsibleSection>
            <button
              type="button"
              className="btn-primary"
              disabled={opBusy || !target.canRun}
              title={target.reason}
              onClick={() =>
                void runOp(() =>
                  estimateNormalsSelectedAction({
                    model: normModel,
                    radius: normRadius,
                    orient: normOrient,
                    convertToDipHsv: normDipHsv,
                  })
                )
              }
            >
              <Compass size={13} />
              <span>{opBusy ? 'Running…' : 'Compute & Orient Normals'}</span>
            </button>
          </section>

          <section className="section-card">
            <div className="section-title">Geometric Features</div>
            <div className="ctrl-row">
              <label>Neighborhood r ({unit})</label>
              <input
                className="num-input"
                type="number"
                step={0.05}
                min={0.01}
                value={gfRadius}
                onChange={(e) => setGfRadius(Number(e.target.value) || 0.5)}
              />
            </div>
            <div className="tab-strip">
              <button className="mini-btn" onClick={() => setGfMask(GEOM_FEATURE_FLAGS.ALL)}>All 17</button>
              <button
                className="mini-btn"
                onClick={() =>
                  setGfMask(
                    GEOM_FEATURE_FLAGS.ROUGHNESS |
                      GEOM_FEATURE_FLAGS.PLANARITY |
                      GEOM_FEATURE_FLAGS.LINEARITY |
                      GEOM_FEATURE_FLAGS.VERTICALITY
                  )
                }
              >
                Core 4
              </button>
              <button className="mini-btn" onClick={() => setGfMask(0)}>None</button>
            </div>
            <CollapsibleSection title="Advanced Feature Selection (17)" defaultOpen={false}>
              <div className="feature-check-grid">
                {FEATURE_ITEMS.map((item) => (
                  <label key={item.label} className="checkbox-label" style={{ fontSize: 'var(--text-xs)' }}>
                    <input
                      type="checkbox"
                      checked={(gfMask & item.flag) !== 0}
                      onChange={() => setGfMask((m) => m ^ item.flag)}
                    />
                    {item.label}
                  </label>
                ))}
              </div>
            </CollapsibleSection>
            <button
              type="button"
              className="btn-primary"
              style={{ marginTop: 6 }}
              disabled={opBusy || !target.canRun || gfMask === 0}
              title={target.reason}
              onClick={() => void runOp(() => computeGeomFeaturesSelectedAction(gfRadius, gfMask))}
            >
              <Activity size={13} />
              <span>{opBusy ? 'Running…' : 'Compute Selected Features'}</span>
            </button>
          </section>
        </>
      )}

      {tab === 'regions' && (
        <>
          <section className="section-card">
            <div className="section-title">Connected Components</div>
            <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <label>
                Voxel Size ({unit})
                <input type="number" step={0.05} min={0.005} value={ccVoxel} onChange={(e) => setCcVoxel(Number(e.target.value) || 0.25)} />
              </label>
              <label>
                Min Points
                <input type="number" step={10} min={2} value={ccMinPts} onChange={(e) => setCcMinPts(Number(e.target.value) || 50)} />
              </label>
            </div>
            <CollapsibleSection title="Advanced Options" defaultOpen={false}>
              <label className="checkbox-label">
                <input type="checkbox" checked={ccSplit} onChange={(e) => setCcSplit(e.target.checked)} />
                Split into Separate Clouds
              </label>
            </CollapsibleSection>
            <button
              type="button"
              className="btn-primary"
              disabled={opBusy || !target.canRun}
              title={target.reason}
              onClick={() =>
                void runOp(() =>
                  extractComponentsSelectedAction({
                    voxelSize: ccVoxel,
                    minPoints: ccMinPts,
                    autoColor: true,
                    splitClouds: ccSplit,
                  })
                )
              }
            >
              <Layers size={13} />
              <span>{opBusy ? 'Running…' : 'Extract Connected Components'}</span>
            </button>
          </section>

          <section className="section-card">
            <div className="section-title">Smooth Surface Region Growing</div>
            <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <label>
                Max Gap / r ({unit})
                <input type="number" step={0.05} min={0.01} value={rgRadius} onChange={(e) => setRgRadius(Number(e.target.value) || 0.35)} />
              </label>
              <label>
                Normal Tol (°)
                <input type="number" step={1} min={1} max={89} value={rgAngle} onChange={(e) => setRgAngle(Number(e.target.value) || 15)} />
              </label>
            </div>
            <CollapsibleSection title="Advanced Options" defaultOpen={false}>
              <div className="trs-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
                <label>
                  Thickness ({unit})
                  <input type="number" step={0.01} min={0.002} value={rgThick} onChange={(e) => setRgThick(Number(e.target.value) || 0.08)} />
                </label>
                <label>
                  Min Points
                  <input type="number" step={25} min={5} value={rgMinPts} onChange={(e) => setRgMinPts(Number(e.target.value) || 100)} />
                </label>
              </div>
              <label className="checkbox-label">
                <input type="checkbox" checked={rgSplit} onChange={(e) => setRgSplit(e.target.checked)} />
                Split into Surface Clouds
              </label>
            </CollapsibleSection>
            <button
              type="button"
              className="btn-primary"
              disabled={opBusy || !target.canRun}
              title={target.reason}
              onClick={() =>
                void runOp(() =>
                  regionGrowSelectedAction({
                    searchRadius: rgRadius,
                    maxPlaneDist: rgThick,
                    normalAngleDeg: rgAngle,
                    minPoints: rgMinPts,
                    autoColor: true,
                    splitClouds: rgSplit,
                  })
                )
              }
            >
              <Play size={13} />
              <span>{opBusy ? 'Running…' : 'Grow Smooth Surfaces'}</span>
            </button>
          </section>
        </>
      )}

      {tab === 'sfcalc' && (
        <section className="section-card">
          <div className="section-title">Scalar Field Calculator</div>
          <div className="ctrl-row">
            <label>Output Name</label>
            <input
              className="search-input"
              value={sfOutName}
              onChange={(e) => setSfOutName(e.target.value)}
            />
          </div>
          <textarea
            className="matrix-textarea mono"
            rows={3}
            value={sfExpr}
            onChange={(e) => setSfExpr(e.target.value)}
            placeholder="e.g. sqrt(X^2 + Y^2), clamp(Intensity, 0.2, 0.8), gaussian_smooth(Intensity, 0.25)"
          />
          <div className="tab-strip" style={{ flexWrap: 'wrap', marginTop: 6 }}>
            <button className="mini-btn" onClick={() => { setSfExpr('sqrt(X^2 + Y^2)'); setSfOutName('RadialDist'); }}>
              Radial
            </button>
            <button className="mini-btn" onClick={() => { setSfExpr('normalize(Z)'); setSfOutName('NormZ'); }}>
              Norm Z
            </button>
            <button className="mini-btn" onClick={() => { setSfExpr('gaussian_smooth(Intensity, 0.25)'); setSfOutName('SmoothInt'); }}>
              Gauss Smooth
            </button>
            <button className="mini-btn" onClick={() => { setSfExpr('gradient(Z, 0.5)'); setSfOutName('SlopeGrad'); }}>
              Grad(Z)
            </button>
          </div>
          <button
            type="button"
            className="btn-primary"
            style={{ marginTop: 4 }}
            disabled={opBusy || !target.canRun}
            title={target.reason}
            onClick={() => void runOp(() => evalSfCalcSelectedAction(sfExpr, sfOutName))}
          >
            <Calculator size={13} />
            <span>{opBusy ? 'Evaluating…' : 'Evaluate Expression'}</span>
          </button>
          <div className="empty-hint" style={{ padding: '6px 0 0', fontSize: 'var(--text-xs)' }}>
            <code>GX, GY, GZ</code> are the real coordinates. <code>X, Y, Z</code> are the stored ones, counted from an origin that can differ from cloud to cloud. Variables: <code>X, Y, Z, GX, GY, GZ, R, G, B, Nx, Ny, Nz, Intensity, Classification, Return_Number, Number_Of_Returns, GPS_Time</code> (seconds since the earliest point)<code>, Scan_Angle, Point_Source_ID, User_Data</code> or any named SF. Functions: <code>sqrt, abs, sin, cos, log, exp, min, max, clamp, normalize, gaussian_smooth, gradient</code>.
          </div>
        </section>
      )}
    </div>
  );
};
