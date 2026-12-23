import React, { useEffect, useMemo, useState } from 'react';
import { backdropDismissProps } from '@ui/components/ui/backdropDismiss';
import { ClipboardPaste, Copy, RotateCcw, X } from 'lucide-react';
import {
  IDENTITY_MAT4,
  buildAxisAngleMatrix4,
  buildFromToAxisMatrix4,
  buildTrsMatrix4,
  formatMatrix4Text,
  invertAffineMat4,
  parseMatrix4Text,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { copyWithFeedback } from '@ui/feedback';
import { refreshCloudAfterNativeEdit } from '@ui/actions/workspaceActions';
import { isAlignApplied, isAlignTransform, useAlignResultStore } from '@ui/stores/alignResultStore';
import { NumberScrubber, SegmentedControl, ToggleSwitch } from '@ui/components/ui';

type TransformTab = 'matrix' | 'axisAngle' | 'euler' | 'fromTo';

export const TransformModal: React.FC = () => {
  const open = useSceneStore((s) => s.transformModalOpen);
  const setOpen = useSceneStore((s) => s.setTransformModalOpen);
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);

  const [tab, setTab] = useState<TransformTab>('matrix');
  const [matrixText, setMatrixText] = useState(() => formatMatrix4Text(IDENTITY_MAT4));
  const [ax, setAx] = useState(0);
  const [ay, setAy] = useState(0);
  const [az, setAz] = useState(1);
  const [angleDeg, setAngleDeg] = useState(0);
  const [tx, setTx] = useState(0);
  const [ty, setTy] = useState(0);
  const [tz, setTz] = useState(0);
  const [rx, setRx] = useState(0);
  const [ry, setRy] = useState(0);
  const [rz, setRz] = useState(0);
  const [fromX, setFromX] = useState(0);
  const [fromY, setFromY] = useState(0);
  const [fromZ, setFromZ] = useState(1);
  const [toX, setToX] = useState(0);
  const [toY, setToY] = useState(1);
  const [toZ, setToZ] = useState(0);

  const [applyInverse, setApplyInverse] = useState(false);
  const lastAlign = useAlignResultStore((st) => (st.result?.ok ? st.result : null));
  const [applyToGlobal, setApplyToGlobal] = useState(true);
  const [busy, setBusy] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const targetEntities = useMemo(
    () =>
      selectedIds
        .map((id) => entities[id])
        .filter((e) => e && (e.kind === 'pointcloud' || e.kind === 'mesh')),
    [selectedIds, entities]
  );

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, setOpen]);

  if (!open) return null;

  const computeEffectiveMatrix = (): number[] | null => {
    let base: number[] | null = null;
    if (tab === 'matrix') {
      base = parseMatrix4Text(matrixText);
    } else if (tab === 'axisAngle') {
      base = buildAxisAngleMatrix4(ax, ay, az, angleDeg, tx, ty, tz);
    } else if (tab === 'euler') {
      base = buildTrsMatrix4(tx, ty, tz, rx, ry, rz);
    } else {
      base = buildFromToAxisMatrix4([fromX, fromY, fromZ], [toX, toY, toZ]);
    }
    if (!base) return null;
    if (applyInverse) {
      return invertAffineMat4(base);
    }
    return base;
  };

  const handlePasteClipboard = async () => {
    try {
      const txt = await navigator.clipboard.readText();
      if (txt) {
        setMatrixText(txt);
        setErrMsg(null);
      }
    } catch {
      setErrMsg('Clipboard read blocked; paste with Ctrl+V.');
    }
  };

  const handleApply = async () => {
    const mat = computeEffectiveMatrix();
    if (!mat) {
      setErrMsg('Invalid or singular 4×4 transformation matrix.');
      return;
    }
    if (targetEntities.length === 0) {
      setErrMsg('Select at least one Point Cloud or Triangle Mesh in the DB Tree.');
      return;
    }

    setBusy(true);
    setErrMsg(null);
    const store = useSceneStore.getState();
    // 10.13: applying the alignment result here counts as applying it in the Align panel too.
    const alignStore = useAlignResultStore.getState();
    const isAlignResult = tab === 'matrix' && isAlignTransform(parseMatrix4Text(matrixText), alignStore.result);
    try {
      for (const ent of targetEntities) {
        if (ent.kind === 'pointcloud') {
          if (applyToGlobal && ent.cloudId !== null) {
            // 11.0 review S-03: the opposite of a move this result made puts the cloud back where
            // it was: it is then no longer moved (not "moved the other way").
            const st = useAlignResultStore.getState();
            const undoesMove =
              isAlignResult &&
              isAlignApplied(st.applied, ent.id, ent.cloudSummary?.version) &&
              Boolean(st.inverted[ent.id]) !== applyInverse;
            const updated = await window.cnori.applyTransformToCloud(ent.cloudId, mat, true);
            await refreshCloudAfterNativeEdit(ent.id, updated, undefined, `Bake transform ${ent.name}`);
            const v = useSceneStore.getState().entities[ent.id]?.cloudSummary?.version;
            if (undoesMove) alignStore.forgetApplied(ent.id);
            else if (isAlignResult && v !== undefined) alignStore.markApplied(ent.id, v, applyInverse);
          } else {
            store.applyMatrixTransform(ent.id, mat, 'Apply Transform (Ctrl+T)');
          }
        } else if (ent.kind === 'mesh' && ent.meshId != null) {
          const updated = await window.cnori.applyTransformToMesh(ent.meshId, mat, applyToGlobal);
          store.updateMeshSummary(ent.id, updated);
        }
      }
      store.log(
        'ok',
        `Applied ${applyInverse ? 'inverse ' : ''}4×4 transform (${tab}, ${applyToGlobal ? 'global bake' : 'scene node'}) to ${targetEntities.map((e) => e.name).join(', ')}${isAlignResult ? ' (the last alignment result)' : ''}.`,
        {
          title: `Moved ${targetEntities.length === 1 ? targetEntities[0].name : `${targetEntities.length} items`}`,
          ...(applyToGlobal ? { message: 'The coordinates themselves were changed.' } : {}),
        }
      );
      setOpen(false);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="palette-backdrop" {...backdropDismissProps(() => setOpen(false))}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Apply Transformation"
        className="palette-modal fui-reticle"
        style={{ width: 540 }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="settings-head">
          <div>
            <div className="settings-title">Transform</div>
            <div style={{ fontSize: 'var(--text-sm)', color: 'var(--text-muted)' }}>
              Targets:{' '}
              {targetEntities.length > 0
                ? targetEntities.map((e) => e.name).join(', ')
                : 'None selected'}
            </div>
          </div>
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 26, height: 26 }}
            aria-label="Close Transform Modal"
            onClick={() => setOpen(false)}
          >
            <X size={15} />
          </button>
        </div>

        <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <SegmentedControl
            fullWidth
            accentActive
            value={tab}
            options={[
              { value: 'matrix', label: '4×4 Matrix' },
              { value: 'euler', label: 'Translate / Rotate' },
              { value: 'axisAngle', label: 'Axis-Angle' },
              { value: 'fromTo', label: 'From → To' },
            ]}
            onChange={setTab}
          />

          {tab === 'matrix' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              <textarea
                className="matrix-textarea mono"
                value={matrixText}
                onChange={(e) => setMatrixText(e.target.value)}
                rows={5}
                style={{ fontSize: 'var(--text-base)', padding: 9 }}
              />
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => void handlePasteClipboard()}
                >
                  <ClipboardPaste size={12} />
                  <span>Paste Clipboard</span>
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  disabled={!lastAlign}
                  title={
                    lastAlign
                      ? `Fill in the last alignment result (RMS = ${lastAlign.rms.toFixed(6)} m)`
                      : 'Run an alignment first (Align panel)'
                  }
                  onClick={() => {
                    if (!lastAlign) return;
                    setTab('matrix');
                    setMatrixText(formatMatrix4Text(lastAlign.transform));
                    setErrMsg(null);
                  }}
                >
                  <span>Last Alignment</span>
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => void copyWithFeedback(matrixText, 'the 4×4 matrix')}
                >
                  <Copy size={12} />
                  <span>Copy</span>
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => setMatrixText(formatMatrix4Text(IDENTITY_MAT4))}
                >
                  <RotateCcw size={12} />
                  <span>Identity</span>
                </button>
              </div>
            </div>
          )}

          {tab === 'euler' && (
            <div className="trs-grid">
              <NumberScrubber label="Tx" unit="m" value={tx} step={0.1} precision={3} onChange={setTx} />
              <NumberScrubber label="Ty" unit="m" value={ty} step={0.1} precision={3} onChange={setTy} />
              <NumberScrubber label="Tz" unit="m" value={tz} step={0.1} precision={3} onChange={setTz} />
              <NumberScrubber label="Rx" unit="°" value={rx} step={1} precision={2} onChange={setRx} />
              <NumberScrubber label="Ry" unit="°" value={ry} step={1} precision={2} onChange={setRy} />
              <NumberScrubber label="Rz" unit="°" value={rz} step={1} precision={2} onChange={setRz} />
            </div>
          )}

          {tab === 'axisAngle' && (
            <div className="trs-grid">
              <NumberScrubber label="Ax" value={ax} step={0.1} precision={3} onChange={setAx} />
              <NumberScrubber label="Ay" value={ay} step={0.1} precision={3} onChange={setAy} />
              <NumberScrubber label="Az" value={az} step={0.1} precision={3} onChange={setAz} />
              <NumberScrubber label="θ" unit="°" value={angleDeg} step={1} precision={2} onChange={setAngleDeg} />
              <div />
              <div />
              <NumberScrubber label="Tx" unit="m" value={tx} step={0.1} precision={3} onChange={setTx} />
              <NumberScrubber label="Ty" unit="m" value={ty} step={0.1} precision={3} onChange={setTy} />
              <NumberScrubber label="Tz" unit="m" value={tz} step={0.1} precision={3} onChange={setTz} />
            </div>
          )}

          {tab === 'fromTo' && (
            <div className="trs-grid">
              <NumberScrubber label="From X" value={fromX} step={0.1} precision={3} onChange={setFromX} />
              <NumberScrubber label="From Y" value={fromY} step={0.1} precision={3} onChange={setFromY} />
              <NumberScrubber label="From Z" value={fromZ} step={0.1} precision={3} onChange={setFromZ} />
              <NumberScrubber label="To X" value={toX} step={0.1} precision={3} onChange={setToX} />
              <NumberScrubber label="To Y" value={toY} step={0.1} precision={3} onChange={setToY} />
              <NumberScrubber label="To Z" value={toZ} step={0.1} precision={3} onChange={setToZ} />
            </div>
          )}

          <div className="section-card" style={{ marginBottom: 0 }}>
            <ToggleSwitch
              label="Apply Inverse"
              description="Invert affine matrix before applying"
              checked={applyInverse}
              onChange={setApplyInverse}
            />
            <ToggleSwitch
              label="Bake to Global Coordinates"
              description="Write transformed points directly (double[3] shift safe)"
              checked={applyToGlobal}
              onChange={setApplyToGlobal}
            />
          </div>

          {errMsg && (
            <div style={{ color: 'var(--danger)', fontSize: 'var(--text-sm)' }}>{errMsg}</div>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
            <button type="button" className="ui-btn" onClick={() => setOpen(false)}>
              Cancel
            </button>
            <button
              type="button"
              className="ui-btn primary"
              disabled={busy}
              onClick={() => void handleApply()}
            >
              {busy ? 'Applying…' : 'Apply Transformation'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
