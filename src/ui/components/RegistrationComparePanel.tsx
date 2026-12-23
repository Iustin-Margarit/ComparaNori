import React, { useMemo, useState } from 'react';
import {
  Activity,
  ArrowLeftRight,
  Box,
  Check,
  Copy,
  Crosshair,
  Download,
  GitCompareArrows,
  Layers,
  Move,
  Palette,
  Play,
  Sparkles,
} from 'lucide-react';
import type {
  DistanceStatsResult,
  IcpResult,
  MeshShadingMode,
  PointPairInput,
  RotationLockMode,
} from '@shared/ipc';
import { copyWithFeedback } from '@ui/feedback';
import { formatMatrix4Text, invertAffineMat4, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import {
  isAlignApplied,
  restoreAlignResult,
  scanForTargets,
  snapshotAlignResult,
  useAlignResultStore,
} from '@ui/stores/alignResultStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useToolStore } from '@ui/stores/toolStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import {
  createDemoMeshAction,
  exportSelectedMeshAction,
  fitCameraToSelectionOrAll,
  refreshCloudAfterNativeEdit,
  sampleSelectedMeshAction,
  toggleDistinctCloudColorsAction,
} from '@ui/actions/workspaceActions';
import { jobApi } from '../actions/jobApi';
import { runCompareAction } from '@ui/actions/compareActions';
import { CollapsibleSection, SegmentedControl, rangeFill } from '@ui/components/ui';
import { isPairRunnable, operatorClouds, operatorMeshes, pairBlockedReason, resolvePair, resolveSingle } from './pairPicker';
import { RunHint } from './ui/RunHint';

export const RegistrationComparePanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const updateMeshDisplay = useSceneStore((s) => s.updateMeshDisplay);
  const annotations = useToolStore((s) => s.annotations);

  const tab = useUiPrefsStore((s) => s.compareTab);
  const setTab = useUiPrefsStore((s) => s.setCompareTab);
  const [busy, setBusy] = useState(false);

  // 10.12 P1-2: only visible, loaded entities are offered; defaults follow the selection.
  const cloudEntities = useMemo(() => operatorClouds(entities), [entities]);
  const labeledClouds = useMemo(
    () => cloudEntities.filter((e) => (e.cloudSummary?.hasLabels || e.labels.length > 0)),
    [cloudEntities]
  );
  const meshEntities = useMemo(() => operatorMeshes(entities), [entities]);
  const selectedMesh = useMemo(() => {
    for (const id of selectedIds) {
      const e = entities[id];
      if (e?.kind === 'mesh') return e;
    }
    return null;
  }, [entities, selectedIds]);

  // --- 6.2 Align state ---
  const [refTargetEid, setRefTargetEid] = useState<string>('');
  const [aliTargetEid, setAliTargetEid] = useState<string>('');
  /** null = automatic (the scan named after the aligned targets); '' = compute the matrix only. */
  const [linkedScanEid, setLinkedScanEid] = useState<string | null>(null);
  const [adjustScale, setAdjustScale] = useState(false);
  const [rotLock, setRotLock] = useState<RotationLockMode>('free');
  const [txFree, setTxFree] = useState(true);
  const [tyFree, setTyFree] = useState(true);
  const [tzFree, setTzFree] = useState(true);
  const [manualPairs, setManualPairs] = useState<PointPairInput[]>([]);
  // 10.13 L3: the result and the entities it already moved live in a store, so they survive the
  // panel unmounting (another operator opened, dock closed).
  const storedAlignResult = useAlignResultStore((s) => s.result);
  const alignApplied = useAlignResultStore((s) => s.applied);
  const alignRefTargetId = useAlignResultStore((s) => s.refTargetId);
  const alignAliTargetId = useAlignResultStore((s) => s.aliTargetId);
  // 11.0 review U-03: a result whose target clouds were both deleted is not offered (it stays in
  // the store, so undoing the delete brings it back).
  const alignResult =
    storedAlignResult && (entities[alignRefTargetId] || entities[alignAliTargetId]) ? storedAlignResult : null;
  const isApplied = (id: string) => isAlignApplied(alignApplied, id, entities[id]?.cloudSummary?.version);
  const [applyToEid, setApplyToEid] = useState<string>('');
  /** null = automatic: the inverse for a reference-side cloud, the result itself otherwise. */
  const [applyInverse, setApplyInverse] = useState<boolean | null>(null);

  // --- 6.3 ICP state ---
  const [icpRefEid, setIcpRefEid] = useState<string>('');
  const [icpAliEid, setIcpAliEid] = useState<string>('');
  const [icpMode, setIcpMode] = useState<'pointToPoint' | 'pointToPlane'>('pointToPlane');
  const [icpOverlap, setIcpOverlap] = useState(100);
  const [icpSamples, setIcpSamples] = useState(50_000);
  const [icpMaxIters, setIcpMaxIters] = useState(40);
  const [icpKernel, setIcpKernel] = useState<'none' | 'huber' | 'tukey'>('huber');
  const [icpScale, setIcpScale] = useState(false);
  const [icpResult, setIcpResult] = useState<IcpResult | null>(null);

  // --- 6.4-6.6 Compare & Mesh state ---
  const [cmpMode, setCmpMode] = useState<'c2c' | 'c2m' | 'm3c2'>('c2c');
  const [cmpRefEid, setCmpRefEid] = useState<string>('');
  const [cmpTargetEid, setCmpTargetEid] = useState<string>('');
  const [cmpMeshEid, setCmpMeshEid] = useState<string>('');
  const [c2cModel, setC2cModel] = useState<'none' | 'plane' | 'tri2d5' | 'quadric'>('none');
  const [c2cK, setC2cK] = useState(12);
  const [c2cSplitXyz, setC2cSplitXyz] = useState(false);
  const [c2mSigned, setC2mSigned] = useState(true);
  const [c2mFlip, setC2mFlip] = useState(false);
  const [m3c2D, setM3c2D] = useState(0.5);
  const [m3c2d, setM3c2d] = useState(0.5);
  const [m3c2Depth, setM3c2Depth] = useState(2.0);
  const [m3c2RegErr, setM3c2RegErr] = useState(0.01);
  const [meshSampleCount, setMeshSampleCount] = useState(50_000);
  const [distStats, setDistStats] = useState<DistanceStatsResult | null>(null);

  const cloudIds = cloudEntities.map((c) => c.id);
  const labeledIds = labeledClouds.map((c) => c.id);
  const meshIds = meshEntities.map((m) => m.id);
  const alignPair = resolvePair(labeledIds.length >= 2 ? labeledIds : cloudIds, selectedIds, {
    ref: refTargetEid,
    target: aliTargetEid,
  });
  const icpPair = resolvePair(cloudIds, selectedIds, { ref: icpRefEid, target: icpAliEid });
  const cmpPair = resolvePair(cloudIds, selectedIds, { ref: cmpRefEid, target: cmpTargetEid });
  const effectiveRefTarget = alignPair.ref;
  const effectiveAliTarget = alignPair.target;
  const effectiveIcpRef = icpPair.ref;
  const effectiveIcpAli = icpPair.target;
  const effectiveCmpRef = cmpPair.ref;
  const effectiveCmpMesh = resolveSingle(meshIds, selectedIds, cmpMeshEid);
  // C2M compares one cloud against a mesh: the cloud side is a single pick.
  const effectiveCmpTarget = cmpMode === 'c2m' ? resolveSingle(cloudIds, selectedIds, cmpTargetEid) : cmpPair.target;
  // Scans are the clouds without TargetID labels; a target file is matched to its scan by name.
  const scanClouds = cloudEntities.filter((c) => !labeledIds.includes(c.id));
  const effectiveLinkedScan =
    linkedScanEid === null
      ? scanForTargets(entities[effectiveAliTarget]?.name ?? '', scanClouds, effectiveAliTarget)
      : cloudIds.includes(linkedScanEid)
        ? linkedScanEid
        : '';
  // 10.13 L3: "Apply to cloud…" offers every cloud this result has not moved yet. It pre-selects
  // the scan named after the aligned targets; a reference-side cloud (the reference targets or
  // their scan) gets the inverse by default, which moves it onto the aligned side instead.
  const resultRefScan = scanForTargets(entities[alignRefTargetId]?.name ?? '', scanClouds, alignRefTargetId);
  const resultAliScan = scanForTargets(entities[alignAliTargetId]?.name ?? '', scanClouds, alignAliTargetId);
  const applyChoices = cloudEntities.filter((c) => !isApplied(c.id));
  const isApplyChoice = (id: string) => applyChoices.some((c) => c.id === id);
  // Pre-select only while neither scan has moved: once one side moved, moving the other too would
  // undo the alignment, so that stays the user's explicit choice.
  const scanAlreadyMoved = [resultAliScan, resultRefScan].some((id) => id !== '' && isApplied(id));
  const effectiveApplyTo = isApplyChoice(applyToEid)
    ? applyToEid
    : !scanAlreadyMoved && isApplyChoice(resultAliScan)
      ? resultAliScan
      : '';
  const isRefSide = (id: string) => id !== '' && (id === resultRefScan || id === alignRefTargetId);
  const effectiveApplyInverse = applyInverse ?? isRefSide(effectiveApplyTo);
  const versionOf = (id: string) => useSceneStore.getState().entities[id]?.cloudSummary?.version;
  const cmpRunnable =
    cmpMode === 'c2m'
      ? effectiveCmpMesh !== '' && effectiveCmpTarget !== ''
      : isPairRunnable(cmpPair);
  const alignCandidates = labeledIds.length >= 2 ? labeledIds.length : cloudIds.length;
  const alignBlocked =
    alignCandidates < 2
      ? 'Load two target clouds first (files with TargetID, X, Y, Z columns, one per scan). Hidden clouds are not offered.'
      : pairBlockedReason(alignPair, alignCandidates, 'reference targets', 'aligned targets');
  const icpBlocked = pairBlockedReason(icpPair, cloudIds.length, 'reference cloud', 'aligned cloud');
  const cmpBlocked =
    cmpMode === 'c2m'
      ? meshIds.length === 0
        ? 'Load a mesh first: cloud-to-mesh measures distances to a mesh.'
        : effectiveCmpMesh === ''
          ? 'Choose the reference mesh above.'
          : effectiveCmpTarget === ''
            ? 'Choose the compared cloud above.'
            : ''
      : pairBlockedReason(cmpPair, cloudIds.length, 'reference cloud', 'compared cloud');

  /**
   * 11.0 review S-02: everything one Align action moves is one undo step, and that step also puts
   * back the alignment result's state, so the panel never disagrees with the clouds after Ctrl+Z.
   */
  const withAlignUndoGroup = async (label: string, run: () => Promise<void>) => {
    const before = snapshotAlignResult();
    const start = useHistoryStore.getState().beginGroup();
    try {
      await run();
    } finally {
      if (useHistoryStore.getState().undoStack.length > start) {
        const after = snapshotAlignResult();
        useHistoryStore.getState().executeCommand({
          label: 'Alignment result',
          execute: () => restoreAlignResult(after),
          undo: () => restoreAlignResult(before),
        });
      }
      useHistoryStore.getState().endGroup(start, label);
    }
  };

  const runTargetIdAutoAlign = () => withAlignUndoGroup('TargetID Auto-Align', runTargetIdAutoAlignSteps);

  const runTargetIdAutoAlignSteps = async () => {
    const scanEnt = effectiveLinkedScan ? entities[effectiveLinkedScan] : undefined;
    // 10.13: the last run already moved these targets onto each other, so solving again would give
    // the identity and replace the real result (the user copied that identity into Ctrl+T and
    // "nothing happened"). Keep the result; a newly chosen scan gets it instead.
    if (
      alignResult?.ok &&
      isApplied(alignAliTargetId) &&
      [alignRefTargetId, alignAliTargetId].sort().join('|') === [effectiveRefTarget, effectiveAliTarget].sort().join('|')
    ) {
      const refName = entities[alignRefTargetId]?.name ?? 'the reference targets';
      const aliName = entities[alignAliTargetId]?.name ?? 'the aligned targets';
      // 10.13 follow-up 6: the user swapped sides (the scan to move now belongs to the reference
      // targets). Applying the stored inverse to it would move it to where the other scan *was*,
      // and the scans would come apart. Instead move back what the result moved, then solve again
      // with the roles as chosen now; every step is an ordinary undoable edit.
      // 11.0 review S-01: the same holds for the aligned-side scan once a scan of the other side
      // has moved (an inverse Apply / Ctrl+T moved the reference scan onto the aligned side).
      if (scanEnt && !isApplied(scanEnt.id) && (isRefSide(scanEnt.id) || scanAlreadyMoved)) {
        const reverted = await revertAlignResult();
        if (!reverted) return;
        useSceneStore
          .getState()
          .log('info', `Moved ${reverted.join(', ')} back to undo the previous alignment; aligning the other way now.`);
        await solveTargetIdAlign(scanEnt);
        return;
      }
      if (scanEnt && isApplyChoice(scanEnt.id)) {
        await applyAlignResultTo(scanEnt.id, isRefSide(scanEnt.id));
      } else {
        useSceneStore
          .getState()
          .log(
            'info',
            `${aliName} is already aligned onto ${refName} (RMS = ${alignResult.rms.toFixed(6)} m); the result is kept. ` +
              (scanEnt
                ? `${scanEnt.name} was already moved by it.`
                : 'Choose a scan in "Apply To Scan" or "Apply to cloud…" to move it, or press Ctrl+Z to undo and align again.'),
            { title: `${aliName} is already aligned onto ${refName}`, message: 'The earlier result is kept.' }
          );
      }
      return;
    }
    await solveTargetIdAlign(scanEnt);
  };

  /**
   * 10.13 follow-up 6: moves every cloud the current result moved back where it was (the opposite
   * transform of the one applied, as undoable edits). Returns their names, or null on failure.
   */
  const revertAlignResult = async (): Promise<string[] | null> => {
    const st = useAlignResultStore.getState();
    if (!st.result?.ok) return [];
    const inverseMat = invertAffineMat4(st.result.transform);
    if (!inverseMat) return null;
    const names: string[] = [];
    setBusy(true);
    try {
      for (const id of Object.keys(st.applied)) {
        const ent = useSceneStore.getState().entities[id];
        if (!ent?.cloudId || !isAlignApplied(st.applied, id, ent.cloudSummary?.version)) continue;
        const mat = st.inverted[id] ? st.result.transform : inverseMat;
        const updated = await window.cnori.applyTransformToCloud(ent.cloudId, mat, true);
        await refreshCloudAfterNativeEdit(id, updated, undefined, `Align ${ent.name} (move back)`);
        names.push(ent.name);
      }
      useAlignResultStore.getState().setResult(null);
      return names;
    } catch (err) {
      useSceneStore
        .getState()
        .log('error', `Moving back the previous alignment failed: ${err instanceof Error ? err.message : String(err)}`);
      return null;
    } finally {
      setBusy(false);
    }
  };

  const solveTargetIdAlign = async (scanEnt: SceneEntity | undefined) => {
    const entities = useSceneStore.getState().entities;
    // 10.13: the scan to move may be either side. When it is the reference targets' scan, the
    // roles swap: the aligned targets (and their scan) stay put, and this scan moves onto them.
    const swap =
      scanEnt !== undefined &&
      scanEnt.id === scanForTargets(entities[effectiveRefTarget]?.name ?? '', scanClouds, effectiveRefTarget);
    const refEnt = entities[swap ? effectiveAliTarget : effectiveRefTarget];
    const aliEnt = entities[swap ? effectiveRefTarget : effectiveAliTarget];
    if (!refEnt?.cloudId || !aliEnt?.cloudId) return;
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob('TargetID Auto-Align', 'Matching targets...');
    setBusy(true);
    try {
      const res = await jobApi(jid, 0, 0.7).alignByTargetLabels(
        refEnt.cloudId,
        aliEnt.cloudId,
        scanEnt?.cloudId ?? 0,
        {
          adjustScale,
          rotationLock: rotLock,
          translateX: txFree,
          translateY: tyFree,
          translateZ: tzFree,
        }
      );
      const pair = { refTargetId: refEnt.id, aliTargetId: aliEnt.id };
      useAlignResultStore.getState().setResult(res, pair);
      const applied: Record<string, number> = {};
      if (scanEnt && res.updatedScan) {
        await refreshCloudAfterNativeEdit(scanEnt.id, res.updatedScan, undefined, `Align ${scanEnt.name} (TargetID)`, jobApi(jid, 0.7, 0.95));
        const v = versionOf(scanEnt.id);
        if (v !== undefined) {
          applied[scanEnt.id] = v;
          // Recorded now: if moving the targets fails or is cancelled, the scan must not be offered
          // (and moved) a second time.
          useAlignResultStore.getState().markApplied(scanEnt.id, v);
        }
      }
      // 10.13 L3: the aligned targets move with the scan, so their IDs sit on the reference targets
      // and a second run solves the identity instead of moving the scan twice.
      if (aliEnt.id !== scanEnt?.id) {
        const movedTargets = await window.cnori.applyTransformToCloud(aliEnt.cloudId, res.transform, true);
        await refreshCloudAfterNativeEdit(aliEnt.id, movedTargets, undefined, `Align ${aliEnt.name} (TargetID)`, jobApi(jid, 0.95, 1));
        const v = versionOf(aliEnt.id);
        if (v !== undefined) applied[aliEnt.id] = v;
      }
      useAlignResultStore.getState().setResult(res, pair, applied);
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `TargetID Auto-Align matched ${res.pairCount} targets: RMS = ${res.rms.toFixed(6)} m (scale=${res.scale.toFixed(6)}) in ${res.elapsedMs.toFixed(2)} ms${scanEnt ? ` -> moved ${scanEnt.name} and ${aliEnt.name} onto ${refEnt.name}` : ''}`,
        {
          title: scanEnt ? `Aligned ${scanEnt.name} onto ${refEnt.name}` : `Matched ${res.pairCount} targets`,
          message: `${res.pairCount} targets, RMS error ${(res.rms * 1000).toFixed(2)} mm`,
        }
      );
      fitCameraToSelectionOrAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `TargetID Auto-Align failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  /** 10.13 L3: bakes the current alignment result into one more cloud (once per result). */
  const applyAlignResultTo = (eid: string, inverseOverride?: boolean) =>
    withAlignUndoGroup(`Apply alignment to ${entities[eid]?.name ?? 'cloud'}`, () =>
      applyAlignResultSteps(eid, inverseOverride)
    );

  const applyAlignResultSteps = async (eid: string, inverseOverride?: boolean) => {
    const ent = entities[eid];
    if (!alignResult?.ok || !ent?.cloudId || !isApplyChoice(eid)) return;
    const scene = useSceneStore.getState();
    setBusy(true);
    try {
      const inverse = inverseOverride ?? effectiveApplyInverse;
      const mat = inverse ? invertAffineMat4(alignResult.transform) : alignResult.transform;
      if (!mat) throw new Error('the alignment matrix cannot be inverted');
      const updated = await window.cnori.applyTransformToCloud(ent.cloudId, mat, true);
      await refreshCloudAfterNativeEdit(
        ent.id,
        updated,
        undefined,
        `Align ${ent.name} (apply ${inverse ? 'inverse ' : ''}result)`
      );
      const v = versionOf(eid);
      if (v !== undefined) useAlignResultStore.getState().markApplied(eid, v, inverse);
      setApplyToEid('');
      setApplyInverse(null);
      const onto = entities[inverse ? alignAliTargetId : alignRefTargetId]?.name;
      scene.log(
        'ok',
        `Applied the ${inverse ? 'inverse ' : ''}alignment (RMS = ${alignResult.rms.toFixed(6)} m) to ${ent.name}${onto ? `, onto ${onto}` : ''}.`
      );
    } catch (err) {
      scene.log('error', `Applying the alignment to ${ent.name} failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const addPairFromLastTwoPicks = () => {
    if (annotations.length < 2) {
      useSceneStore.getState().log('warn', 'Pick a point on each cloud with the Pick tool first.');
      return;
    }
    const pRef = annotations[annotations.length - 2];
    const pAli = annotations[annotations.length - 1];
    setManualPairs((prev) => [
      ...prev,
      {
        label: `P${prev.length + 1}`,
        refPt: [...pRef.globalXyz] as [number, number, number],
        alignedPt: [...pAli.globalXyz] as [number, number, number],
        enabled: true,
      },
    ]);
  };

  const computeManualPairs = async (applyToScan: boolean) => {
    const scene = useSceneStore.getState();
    setBusy(true);
    try {
      const res = await window.cnori.alignPointPairs(manualPairs, {
        adjustScale,
        rotationLock: rotLock,
        translateX: txFree,
        translateY: tyFree,
        translateZ: tzFree,
      });
      useAlignResultStore.getState().setResult(res);
      if (!res.ok) {
        scene.log('warn', res.error);
        return;
      }
      if (applyToScan && effectiveLinkedScan && entities[effectiveLinkedScan]?.cloudId) {
        const scanEnt = entities[effectiveLinkedScan];
        const updated = await window.cnori.applyTransformToCloud(scanEnt.cloudId!, res.transform, true);
        await refreshCloudAfterNativeEdit(scanEnt.id, updated, undefined, `Point-pair alignment ${scanEnt.name}`);
        const v = versionOf(scanEnt.id);
        if (v !== undefined) useAlignResultStore.getState().markApplied(scanEnt.id, v);
        scene.log('ok', `Applied Point-Pair alignment (RMS=${res.rms.toFixed(6)} m) to ${scanEnt.name}`);
      } else {
        scene.log('ok', `Point-Pair preview: ${res.pairCount} pairs, RMS = ${res.rms.toFixed(6)} m`);
      }
    } catch (err) {
      scene.log('error', `Point-Pair alignment failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const handleRunIcp = async () => {
    const refEnt = entities[effectiveIcpRef];
    const aliEnt = entities[effectiveIcpAli];
    if (!refEnt?.cloudId || !aliEnt?.cloudId || refEnt.id === aliEnt.id) {
      useSceneStore.getState().log('warn', 'Choose two different clouds for Reference and Aligned.');
      return;
    }
    const scene = useSceneStore.getState();
    const jobs = useJobStore.getState();
    const jid = jobs.startJob(`ICP (${icpMode})`, `Aligning ${aliEnt.name} -> ${refEnt.name}...`);
    setBusy(true);
    try {
      const res = await jobApi(jid, 0, 0.8).runIcp(
        refEnt.cloudId,
        aliEnt.cloudId,
        {
          mode: icpMode,
          maxIterations: icpMaxIters,
          sampleLimit: icpSamples,
          overlapRatio: icpOverlap / 100,
          robustKernel: icpKernel,
          adjustScale: icpScale,
          rotationLock: rotLock,
          translateX: txFree,
          translateY: tyFree,
          translateZ: tzFree,
        },
        true
      );
      if (res.cloud) {
        await refreshCloudAfterNativeEdit(aliEnt.id, res.cloud, undefined, `ICP (${icpMode}) ${aliEnt.name}`, jobApi(jid, 0.8, 1));
      }
      setIcpResult(res); // after the move is in the scene: a cancelled run reports nothing
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `ICP (${icpMode}) converged in ${res.iterations} iters: final RMS = ${res.finalRms.toFixed(6)} m (${res.matchedCount.toLocaleString()} pts, ${res.elapsedMs.toFixed(1)} ms)`,
        { title: `Aligned ${aliEnt.name} onto ${refEnt.name}`, message: `RMS error ${(res.finalRms * 1000).toFixed(2)} mm after ${res.iterations} steps` }
      );
      fitCameraToSelectionOrAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `ICP failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleRunCompare = async () => {
    setBusy(true);
    try {
      const res = await runCompareAction(
        cmpMode === 'c2c'
          ? {
              mode: 'c2c',
              refEntityId: effectiveCmpRef,
              compareEntityId: effectiveCmpTarget,
              params: { localModel: c2cModel, kNeighbors: c2cK, splitXyz: c2cSplitXyz },
            }
          : cmpMode === 'c2m'
            ? {
                mode: 'c2m',
                meshEntityId: effectiveCmpMesh,
                compareEntityId: effectiveCmpTarget,
                params: { signedDistance: c2mSigned, flipNormals: c2mFlip },
              }
            : {
                mode: 'm3c2',
                cloud1EntityId: effectiveCmpRef,
                cloud2EntityId: effectiveCmpTarget,
                params: {
                  normalScale: m3c2D,
                  projScale: m3c2d,
                  maxDepth: m3c2Depth,
                  registrationError: m3c2RegErr,
                },
              }
      );
      if (res) setDistStats(res);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel-body inspector-scroll">
      <div style={{ marginBottom: 8 }}>
        <SegmentedControl
          fullWidth
          accentActive
          value={tab}
          options={[
            { value: 'align', label: 'Align', icon: <Crosshair size={12} /> },
            { value: 'icp', label: 'ICP', icon: <GitCompareArrows size={12} /> },
            { value: 'compare', label: 'Compare & Mesh', icon: <Layers size={12} /> },
          ]}
          onChange={setTab}
        />
      </div>

      {/* =====================================================================
          TAB 1: 6.2 Point-Pair & 1-Click Auto-Match by TargetID
         ===================================================================== */}
      {tab === 'align' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="inspector-section">
            <div className="section-title">1-Click Auto-Match by TargetID</div>
            <label className="prop-row">
              <span>Ref Targets</span>
              <select
                value={effectiveRefTarget}
                onChange={(e) => setRefTargetEid(e.target.value)}
                className="compact-select"
              >
                <option value="">— choose a visible cloud —</option>
                {cloudEntities.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} {c.labels.length > 0 ? `(${c.labels.length} IDs)` : ''}
                  </option>
                ))}
              </select>
            </label>
            <label className="prop-row">
              <span>Aligned Targets</span>
              <select
                value={effectiveAliTarget}
                onChange={(e) => setAliTargetEid(e.target.value)}
                className="compact-select"
              >
                <option value="">— choose a visible cloud —</option>
                {cloudEntities.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} {c.labels.length > 0 ? `(${c.labels.length} IDs)` : ''}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="mini-btn"
              style={{ alignSelf: 'flex-end' }}
              disabled={!effectiveRefTarget || !effectiveAliTarget}
              onClick={() => {
                setRefTargetEid(effectiveAliTarget);
                setAliTargetEid(effectiveRefTarget);
                setLinkedScanEid(null);
              }}
              title="Swap which targets stay fixed (reference) and which move (aligned)"
            >
              <ArrowLeftRight size={11} />
              <span>Swap Ref / Aligned</span>
            </button>
            <label className="prop-row">
              <span>Apply To Scan</span>
              <select
                value={effectiveLinkedScan}
                onChange={(e) => setLinkedScanEid(e.target.value)}
                title="The laser scan taken from the same position as the Aligned Targets; it moves with them"
                className="compact-select"
              >
                <option value="">(Compute Matrix Only)</option>
                {cloudEntities.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>

            <CollapsibleSection title="Advanced Constraints" defaultOpen={false}>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', fontSize: 'var(--text-sm)' }}>
                <label>
                  <input type="checkbox" checked={adjustScale} onChange={(e) => setAdjustScale(e.target.checked)} /> Scale
                </label>
                <label>
                  <input type="checkbox" checked={txFree} onChange={(e) => setTxFree(e.target.checked)} /> Tx
                </label>
                <label>
                  <input type="checkbox" checked={tyFree} onChange={(e) => setTyFree(e.target.checked)} /> Ty
                </label>
                <label>
                  <input type="checkbox" checked={tzFree} onChange={(e) => setTzFree(e.target.checked)} /> Tz
                </label>
                <select
                  value={rotLock}
                  onChange={(e) => setRotLock(e.target.value as RotationLockMode)}
                  className="compact-select"
                  style={{ width: 88 }}
                >
                  <option value="free">Rot: Free</option>
                  <option value="z">Rot: Z</option>
                  <option value="x">Rot: X</option>
                  <option value="y">Rot: Y</option>
                  <option value="none">Rot: Lock</option>
                </select>
              </div>
            </CollapsibleSection>

            <button
              className="mini-btn primary"
              style={{ width: '100%', marginTop: 6 }}
              disabled={busy || !isPairRunnable(alignPair)}
              onClick={() => void runTargetIdAutoAlign()}
            >
              <Crosshair size={12} />
              <span>Auto-Match TargetIDs &amp; Align</span>
            </button>
            {!busy && <RunHint reason={alignBlocked} />}
          </div>

          <div className="inspector-section">
            <div className="section-title">Manual Point-Pair Picker ({manualPairs.length})</div>
            <div style={{ display: 'flex', gap: 4 }}>
              <button
                className="mini-btn"
                style={{ flex: 1 }}
                title="Adds a pair from your last two picks: first on the reference cloud, then on the moving cloud"
                onClick={addPairFromLastTwoPicks}
              >
                + Add Pair
              </button>
              <button
                className="mini-btn"
                disabled={manualPairs.length < 3 || busy}
                onClick={() => void computeManualPairs(false)}
              >
                Preview RMS
              </button>
              <button
                className="mini-btn primary"
                disabled={manualPairs.length < 3 || busy || !effectiveLinkedScan}
                onClick={() => void computeManualPairs(true)}
              >
                Apply
              </button>
            </div>
            {!busy && (
              <RunHint
                reason={
                  manualPairs.length < 3
                    ? `Pick at least 3 point pairs to align (${manualPairs.length} so far): pick a point on each cloud, then Add Pair.`
                    : !effectiveLinkedScan
                      ? 'Choose the scan to move under Apply To Scan above.'
                      : ''
                }
              />
            )}
            {manualPairs.length > 0 && (
              <div style={{ fontSize: 'var(--text-xs)', marginTop: 4, maxHeight: 100, overflowY: 'auto' }}>
                {manualPairs.map((p, idx) => (
                  <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label>
                      <input
                        type="checkbox"
                        checked={p.enabled !== false}
                        onChange={(e) =>
                          setManualPairs((prev) =>
                            prev.map((x, i) => (i === idx ? { ...x, enabled: e.target.checked } : x))
                          )
                        }
                      />{' '}
                      {p.label}
                    </label>
                    <button
                      className="mini-btn"
                      onClick={() => setManualPairs((prev) => prev.filter((_, i) => i !== idx))}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {alignResult && alignResult.ok && (
            <div className="inspector-section">
              <div className="section-title">
                Alignment Report • RMS: {alignResult.rms.toFixed(5)} m ({alignResult.pairCount} pairs)
              </div>
              <div style={{ maxHeight: 135, overflowY: 'auto', fontSize: 'var(--text-xs)', fontFamily: 'Consolas, monospace' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                  <thead>
                    <tr style={{ color: 'var(--text-muted)', borderBottom: '1px solid var(--border)' }}>
                      <th align="left">ID</th>
                      <th align="right">dX</th>
                      <th align="right">dY</th>
                      <th align="right">dZ</th>
                      <th align="right">Horz</th>
                      <th align="right">3D Err</th>
                    </tr>
                  </thead>
                  <tbody>
                    {alignResult.residuals.map((r, i) => (
                      <tr key={i}>
                        <td>{r.label}</td>
                        <td align="right">{r.dx.toFixed(4)}</td>
                        <td align="right">{r.dy.toFixed(4)}</td>
                        <td align="right">{r.dz.toFixed(4)}</td>
                        <td align="right">{r.horzErr.toFixed(4)}</td>
                        <td align="right" style={{ color: 'var(--accent)' }}>{r.err3d.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
                <button
                  className="mini-btn"
                  style={{ flex: 1 }}
                  onClick={() => {
                    void copyWithFeedback(formatMatrix4Text(alignResult.transform), 'the 4×4 matrix');
                  }}
                >
                  <Copy size={11} />
                  <span>Copy 4×4 Matrix</span>
                </button>
                <button
                  className="mini-btn"
                  style={{ flex: 1 }}
                  onClick={() => {
                    void copyWithFeedback(alignResult.report, 'the alignment report');
                  }}
                >
                  <Copy size={11} />
                  <span>Copy Report</span>
                </button>
              </div>
              {/* 10.13 L3: targets first, scans later: apply this result to a cloud loaded afterwards. */}
              <div className="hint" style={{ fontSize: 'var(--text-sm)', marginTop: 8, opacity: 0.85 }}>
                {entities[alignAliTargetId] && entities[alignRefTargetId]
                  ? effectiveApplyInverse
                    ? `Inverse: moves the cloud from the ${entities[alignRefTargetId].name} side onto ${entities[alignAliTargetId].name}.`
                    : `Moves the cloud from the ${entities[alignAliTargetId].name} side onto ${entities[alignRefTargetId].name}.`
                  : 'Move another cloud by this alignment:'}
              </div>
              {/* 10.13 follow-up 6: guide, don't block: warn before moving the second scan too. */}
              {scanAlreadyMoved && effectiveApplyTo !== '' && [resultAliScan, resultRefScan].includes(effectiveApplyTo) && (
                <div className="hint" role="alert" style={{ fontSize: 'var(--text-sm)', marginTop: 4, color: 'var(--warn, #e0a030)' }}>
                  {`${[resultAliScan, resultRefScan]
                    .filter((id) => id !== '' && isApplied(id))
                    .map((id) => entities[id]?.name ?? id)
                    .join(', ')} already moved, so the scans should already overlap. Moving ${
                    entities[effectiveApplyTo]?.name ?? 'this cloud'
                  } as well will pull them apart. To align the other way, press Auto-Match with it chosen in "Apply To Scan" instead.`}
                </div>
              )}
              <div style={{ display: 'flex', gap: 4, marginTop: 4 }}>
                <select
                  className="compact-select"
                  style={{ flex: 1, minWidth: 0 }}
                  value={effectiveApplyTo}
                  onChange={(e) => {
                    setApplyToEid(e.target.value);
                    setApplyInverse(null);
                  }}
                  aria-label="Cloud to apply this alignment to"
                >
                  <option value="">Apply to cloud…</option>
                  {applyChoices.map((c) => (
                    <option key={c.id} value={c.id}>
                      {isRefSide(c.id) ? `${c.name} (reference side)` : c.name}
                    </option>
                  ))}
                </select>
                <label
                  style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 'var(--text-sm)', whiteSpace: 'nowrap' }}
                  title="Apply the opposite movement: moves the cloud from the reference side onto the aligned side"
                >
                  <input
                    type="checkbox"
                    checked={effectiveApplyInverse}
                    onChange={(e) => setApplyInverse(e.target.checked)}
                    aria-label="Apply the inverse alignment"
                  />
                  Inverse
                </label>
                <button
                  className="mini-btn primary"
                  disabled={busy || effectiveApplyTo === ''}
                  onClick={() => void applyAlignResultTo(effectiveApplyTo)}
                >
                  <Check size={11} />
                  <span>Apply</span>
                </button>
              </div>
              <button
                className="mini-btn"
                style={{ width: '100%', marginTop: 6 }}
                onClick={() => toggleDistinctCloudColorsAction()}
                title="Give each visible cloud its own solid colour (click again to restore)"
              >
                <Palette size={11} />
                <span>Colour Clouds Differently</span>
              </button>
            </div>
          )}

          <button
            className="mini-btn"
            style={{ width: '100%' }}
            onClick={() => useSceneStore.getState().setTransformModalOpen(true)}
          >
            <Move size={11} />
            <span>Transform… (Ctrl+T)</span>
          </button>
        </div>
      )}

      {/* =====================================================================
          TAB 2: 6.3 High-Speed ICP Fine Registration + Live Convergence Chart
         ===================================================================== */}
      {tab === 'icp' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="inspector-section">
            <div className="section-title">Fine Registration (ICP)</div>
            <label className="prop-row">
              <span>Reference</span>
              <select
                value={effectiveIcpRef}
                onChange={(e) => setIcpRefEid(e.target.value)}
                className="compact-select"
              >
                <option value="">— choose a visible cloud —</option>
                {cloudEntities.map((c) => (
                  <option key={c.id} value={c.id}>{c.name}</option>
                ))}
              </select>
            </label>
            <label className="prop-row">
              <span>Aligned (Moves)</span>
              <select
                value={effectiveIcpAli}
                onChange={(e) => setIcpAliEid(e.target.value)}
                className="compact-select"
              >
                <option value="">— choose a visible cloud —</option>
                {cloudEntities.map((c) => (
                  <option key={c.id} value={c.id}>{c.name}</option>
                ))}
              </select>
            </label>
            <label className="prop-row">
              <span>ICP Metric</span>
              <select
                value={icpMode}
                onChange={(e) => setIcpMode(e.target.value as 'pointToPoint' | 'pointToPlane')}
                className="compact-select"
              >
                <option value="pointToPlane">Point-to-Plane (Fast)</option>
                <option value="pointToPoint">Point-to-Point (Horn)</option>
              </select>
            </label>
            <label className="prop-row">
              <span>Overlap ({icpOverlap}%)</span>
              <input
                type="range"
                style={rangeFill(icpOverlap, 15, 100)}
                min={15}
                max={100}
                step={5}
                value={icpOverlap}
                onChange={(e) => setIcpOverlap(Number(e.target.value))}
              />
            </label>
            <CollapsibleSection title="Advanced Solver" defaultOpen={false}>
              <label className="prop-row">
                <span>Sample Limit</span>
                <input
                  type="number"
                  className="compact-input"
                  value={icpSamples}
                  min={1000}
                  max={500000}
                  step={5000}
                  onChange={(e) => setIcpSamples(Number(e.target.value))}
                />
              </label>
              <label className="prop-row">
                <span>Max Iters</span>
                <input
                  type="number"
                  className="compact-input"
                  value={icpMaxIters}
                  min={5}
                  max={200}
                  onChange={(e) => setIcpMaxIters(Number(e.target.value))}
                />
              </label>
              <label className="prop-row">
                <span>Robust Kernel</span>
                <select
                  value={icpKernel}
                  onChange={(e) => setIcpKernel(e.target.value as 'none' | 'huber' | 'tukey')}
                  className="compact-select"
                >
                  <option value="none">None (L2)</option>
                  <option value="huber">Huber M-Estimator</option>
                  <option value="tukey">Tukey Biweight</option>
                </select>
              </label>
              <label style={{ fontSize: 'var(--text-sm)' }}>
                <input type="checkbox" checked={icpScale} onChange={(e) => setIcpScale(e.target.checked)} /> Adjust Scale
              </label>
            </CollapsibleSection>

            <button
              className="mini-btn primary"
              style={{ width: '100%', marginTop: 6 }}
              disabled={busy || !isPairRunnable(icpPair)}
              onClick={() => void handleRunIcp()}
            >
              <GitCompareArrows size={12} />
              <span>Run ICP &amp; Align Cloud</span>
            </button>
            {!busy && <RunHint reason={icpBlocked} />}
          </div>

          {icpResult && icpResult.rmsHistory.length > 0 && (
            <div className="inspector-section">
              <div className="section-title">
                ICP Convergence • Final RMS: {icpResult.finalRms.toFixed(6)} m ({icpResult.iterations} iters)
              </div>
              <IcpConvergenceChart history={icpResult.rmsHistory} />
              <div style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)', marginTop: 4 }}>
                Matched: {icpResult.matchedCount.toLocaleString()} pts · Time: {icpResult.elapsedMs.toFixed(1)} ms
              </div>
              {/* 11.0 review U-10.5: the ICP matrix for a report or Ctrl+T, as CloudCompare's ICP dialog. */}
              <button
                type="button"
                className="mini-btn"
                style={{ marginTop: 6, width: '100%' }}
                onClick={() => {
                  void copyWithFeedback(formatMatrix4Text(icpResult.transform), 'the 4×4 matrix');
                }}
              >
                <Copy size={11} />
                <span>Copy 4×4 Matrix</span>
              </button>
            </div>
          )}
        </div>
      )}

      {/* =====================================================================
          TAB 3: 6.1 Mesh Engine + 6.4 C2C / 6.5 C2M / 6.6 M3C2 Comparison
         ===================================================================== */}
      {tab === 'compare' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="inspector-section">
            <div className="section-title">Triangle Mesh Studio (OBJ/STL/PLY/GLB)</div>
            <div style={{ display: 'flex', gap: 4 }}>
              <button className="mini-btn" style={{ flex: 1 }} onClick={() => void createDemoMeshAction('icosphere')}>
                + Sphere Mesh
              </button>
              <button className="mini-btn" style={{ flex: 1 }} onClick={() => void createDemoMeshAction('plane')}>
                + Plane Mesh
              </button>
            </div>

            {selectedMesh && selectedMesh.meshSummary && (
              <div style={{ marginTop: 6, fontSize: 'var(--text-sm)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                <div style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{selectedMesh.name}</div>
                <div className="mono" style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>
                  Verts: {selectedMesh.meshSummary.vertexCount.toLocaleString()} • Tris:{' '}
                  {selectedMesh.meshSummary.triangleCount.toLocaleString()}
                  <br />
                  Area: {selectedMesh.meshSummary.surfaceArea.toFixed(3)} m² • Vol:{' '}
                  {selectedMesh.meshSummary.signedVolume.toFixed(3)} m³
                </div>
                <label className="prop-row">
                  <span>Shading</span>
                  <select
                    className="compact-select"
                    value={selectedMesh.meshDisplay?.shadingMode ?? 'pbr'}
                    onChange={(e) =>
                      updateMeshDisplay(selectedMesh.id, {
                        shadingMode: e.target.value as MeshShadingMode,
                      })
                    }
                  >
                    <option value="pbr">Studio PBR</option>
                    <option value="matcap">MatCap Clay</option>
                    <option value="flat">Flat Faceted</option>
                    <option value="smooth">Smooth Gouraud</option>
                    <option value="scalar">Per-Vertex Scalar</option>
                  </select>
                </label>
                <label style={{ fontSize: 'var(--text-sm)' }}>
                  <input
                    type="checkbox"
                    checked={selectedMesh.meshDisplay?.wireframe ?? false}
                    onChange={(e) => updateMeshDisplay(selectedMesh.id, { wireframe: e.target.checked })}
                  />{' '}
                  Wireframe Overlay
                </label>
                <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                  <input
                    type="number"
                    className="compact-input"
                    style={{ width: 80 }}
                    value={meshSampleCount}
                    min={1000}
                    max={5_000_000}
                    step={10000}
                    onChange={(e) => setMeshSampleCount(Number(e.target.value))}
                  />
                  <button
                    className="mini-btn"
                    style={{ flex: 1 }}
                    onClick={() => void sampleSelectedMeshAction(selectedMesh.id, meshSampleCount)}
                  >
                    <Sparkles size={11} />
                    <span>Sample Points</span>
                  </button>
                  <button
                    className="mini-btn"
                    onClick={() => void exportSelectedMeshAction(selectedMesh.id)}
                  >
                    <Download size={11} />
                    <span>Save</span>
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="inspector-section">
            <div className="section-title">Cloud / Mesh Metrology Comparison</div>
            <div style={{ display: 'flex', gap: 4, marginBottom: 6 }}>
              {([
                ['c2c', 'C2C', <ArrowLeftRight size={11} key="c2c" />],
                ['c2m', 'C2M', <Box size={11} key="c2m" />],
                ['m3c2', 'M3C2', <Activity size={11} key="m3c2" />],
              ] as const).map(([m, label, icon]) => (
                <button
                  key={m}
                  className={`mini-btn ${cmpMode === m ? 'primary' : ''}`}
                  style={{ flex: 1 }}
                  onClick={() => setCmpMode(m)}
                >
                  {icon}
                  <span>{label}</span>
                </button>
              ))}
            </div>

            {cmpMode === 'c2c' && (
              <>
                <label className="prop-row">
                  <span>Reference</span>
                  <select className="compact-select" value={effectiveCmpRef} onChange={(e) => setCmpRefEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <label className="prop-row">
                  <span>Compared</span>
                  <select className="compact-select" value={effectiveCmpTarget} onChange={(e) => setCmpTargetEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <CollapsibleSection title="Advanced Options" defaultOpen={false}>
                  <label className="prop-row">
                    <span>Local Model</span>
                    <select
                      className="compact-select"
                      value={c2cModel}
                      onChange={(e) => setC2cModel(e.target.value as 'none' | 'plane' | 'tri2d5' | 'quadric')}
                    >
                      <option value="none">Nearest Neighbor</option>
                      <option value="plane">Least-Squares Plane</option>
                      <option value="tri2d5">2D½ Triangulation</option>
                      <option value="quadric">Quadric Height</option>
                    </select>
                  </label>
                  {c2cModel !== 'none' && (
                    <label className="prop-row">
                      <span>k Neighbors</span>
                      <input
                        type="number"
                        className="compact-input"
                        value={c2cK}
                        min={6}
                        max={64}
                        onChange={(e) => setC2cK(Number(e.target.value))}
                      />
                    </label>
                  )}
                  <label style={{ fontSize: 'var(--text-sm)' }}>
                    <input type="checkbox" checked={c2cSplitXyz} onChange={(e) => setC2cSplitXyz(e.target.checked)} /> Split dX, dY, dZ scalar fields
                  </label>
                </CollapsibleSection>
              </>
            )}

            {cmpMode === 'c2m' && (
              <>
                <label className="prop-row">
                  <span>Ref Mesh</span>
                  <select className="compact-select" value={effectiveCmpMesh} onChange={(e) => setCmpMeshEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {meshEntities.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  </select>
                </label>
                <label className="prop-row">
                  <span>Compared Cloud</span>
                  <select className="compact-select" value={effectiveCmpTarget} onChange={(e) => setCmpTargetEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <div style={{ display: 'flex', gap: 10, fontSize: 'var(--text-sm)' }}>
                  <label>
                    <input type="checkbox" checked={c2mSigned} onChange={(e) => setC2mSigned(e.target.checked)} /> Signed
                  </label>
                  <label>
                    <input type="checkbox" checked={c2mFlip} onChange={(e) => setC2mFlip(e.target.checked)} /> Flip Sign
                  </label>
                </div>
              </>
            )}

            {cmpMode === 'm3c2' && (
              <>
                <label className="prop-row">
                  <span>Cloud 1 (Core)</span>
                  <select className="compact-select" value={effectiveCmpRef} onChange={(e) => setCmpRefEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <label className="prop-row">
                  <span>Cloud 2</span>
                  <select className="compact-select" value={effectiveCmpTarget} onChange={(e) => setCmpTargetEid(e.target.value)}>
                    <option value="">— choose —</option>
                    {cloudEntities.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <label className="prop-row">
                  <span>Normal Scale D</span>
                  <input type="number" step={0.1} className="compact-input" value={m3c2D} onChange={(e) => setM3c2D(Number(e.target.value))} />
                </label>
                <label className="prop-row">
                  <span>Proj Scale d</span>
                  <input type="number" step={0.1} className="compact-input" value={m3c2d} onChange={(e) => setM3c2d(Number(e.target.value))} />
                </label>
                <CollapsibleSection title="Advanced Options" defaultOpen={false}>
                  <label className="prop-row">
                    <span>Max Depth</span>
                    <input type="number" step={0.5} className="compact-input" value={m3c2Depth} onChange={(e) => setM3c2Depth(Number(e.target.value))} />
                  </label>
                  <label className="prop-row">
                    <span>Reg Error (LoD95)</span>
                    <input type="number" step={0.005} className="compact-input" value={m3c2RegErr} onChange={(e) => setM3c2RegErr(Number(e.target.value))} />
                  </label>
                </CollapsibleSection>
              </>
            )}

            <button
              className="mini-btn primary"
              style={{ width: '100%', marginTop: 6 }}
              disabled={busy || !cmpRunnable}
              onClick={() => void handleRunCompare()}
            >
              <Play size={12} />
              <span>Compute {cmpMode.toUpperCase()} Distance</span>
            </button>
            {!busy && <RunHint reason={cmpBlocked} />}
          </div>

          {distStats && (
            <div className="inspector-section">
              <div className="section-title">{distStats.primaryScalarField} Stats</div>
              <div className="stat-box" style={{ fontSize: 'var(--text-xs)' }}>
                Valid: {distStats.validCount.toLocaleString()} pts ({distStats.elapsedMs.toFixed(1)} ms)
                <br />
                Min: {distStats.minVal.toFixed(5)} m | Max: {distStats.maxVal.toFixed(5)} m
                <br />
                Mean: {distStats.mean.toFixed(5)} m | StdDev: {distStats.stdDev.toFixed(5)} m
                <br />
                RMS: {distStats.rms.toFixed(5)} m
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

const IcpConvergenceChart: React.FC<{ history: number[] }> = ({ history }) => {
  const w = 250;
  const h = 76;
  const pad = 8;
  // 11.0 review U-10.5: the curve runs between the two labels, never over them.
  const top = 17;
  const bottom = 12;
  const maxV = Math.max(...history, 1e-9);
  const minV = Math.min(...history, 0);
  const span = Math.max(maxV - minV, 1e-9);

  const pts = history
    .map((v, i) => {
      const x = pad + (history.length <= 1 ? 0 : (i / (history.length - 1)) * (w - pad * 2));
      const y = h - bottom - ((v - minV) / span) * (h - top - bottom);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <svg
      width="100%"
      viewBox={`0 0 ${w} ${h}`}
      style={{ background: 'var(--chart-bg)', borderRadius: 6, border: '1px solid var(--border)' }}
    >
      <polyline fill="none" stroke="var(--accent)" strokeWidth="1.8" points={pts} />
      <text x={pad} y={13} fill="var(--chart-axis)" fontSize="8" fontFamily="var(--font-mono)">
        max {maxV.toExponential(2)}
      </text>
      <text x={pad} y={h - 3} fill="var(--ok)" fontSize="8" fontFamily="var(--font-mono)">
        min {minV.toExponential(2)}
      </text>
    </svg>
  );
};
