import type { C2CParams, C2MParams, DistanceStatsResult, M3C2Params } from '@shared/ipc';
import { isEntityEffectivelyVisible, useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { refreshCloudAfterNativeEdit } from '@ui/actions/workspaceActions';
import { jobApi } from '@ui/actions/jobApi';

/** One Compare-tab run: C2C, signed / unsigned C2M or M3C2, between scene entities. */
export type CompareRequest =
  | { mode: 'c2c'; refEntityId: string; compareEntityId: string; params: C2CParams }
  | { mode: 'c2m'; meshEntityId: string; compareEntityId: string; params: C2MParams }
  | { mode: 'm3c2'; cloud1EntityId: string; cloud2EntityId: string; params: M3C2Params };

/**
 * Runs a Compare-tab distance computation as a UI job and writes the result's scalar field
 * onto the compared cloud. Returns the statistics, or null when the inputs are missing or the
 * job failed or was cancelled.
 *
 * BL-083: every exit after `startJob` ends the job — `finishJob` on success, `failJob` on any
 * error (which the job store turns into 'cancelled' for a cancel). Before, a failed or
 * cancelled comparison stayed 'running' / 'cancelling' in the Jobs panel for good.
 */
export async function runCompareAction(req: CompareRequest): Promise<DistanceStatsResult | null> {
  const scene = useSceneStore.getState();
  const jobs = useJobStore.getState();
  const entities = scene.entities;
  // 10.12 P1-2: never compare hidden entities (same rule as every other operator).
  const inputIds =
    req.mode === 'c2c'
      ? [req.refEntityId, req.compareEntityId]
      : req.mode === 'c2m'
        ? [req.meshEntityId, req.compareEntityId]
        : [req.cloud1EntityId, req.cloud2EntityId];
  const hiddenInput = inputIds.find((id) => entities[id] && !isEntityEffectivelyVisible(entities, id));
  if (hiddenInput) {
    scene.log('warn', `"${entities[hiddenInput].name}" is hidden. Show it in the DB Tree before comparing.`);
    return null;
  }
  let jid: string | null = null;
  try {
    if (req.mode === 'c2c') {
      const refEnt = entities[req.refEntityId];
      const cmpEnt = entities[req.compareEntityId];
      if (!refEnt?.cloudId || !cmpEnt?.cloudId) return null;
      jid = jobs.startJob('C2C Distance', `${cmpEnt.name} vs ${refEnt.name}`);
      const res = await jobApi(jid, 0, 0.8).computeC2CDistance(refEnt.cloudId, cmpEnt.cloudId, req.params);
      await refreshCloudAfterNativeEdit(cmpEnt.id, res.cloud, res.primaryScalarField, `C2C distance ${cmpEnt.name}`, jobApi(jid, 0.8, 1));
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `C2C (${req.params.localModel ?? 'none'}) done in ${res.elapsedMs.toFixed(1)} ms: mean=${res.mean.toFixed(5)} m, std=${res.stdDev.toFixed(5)} m, max=${res.maxVal.toFixed(5)} m`,
        { title: `Distances ready on ${cmpEnt.name}`, message: `Average ${res.mean.toFixed(4)} m, largest ${res.maxVal.toFixed(4)} m` }
      );
      return res;
    }
    if (req.mode === 'c2m') {
      const meshEnt = entities[req.meshEntityId];
      const cmpEnt = entities[req.compareEntityId];
      if (!meshEnt?.meshId || !cmpEnt?.cloudId) return null;
      jid = jobs.startJob('Signed C2M Distance', `${cmpEnt.name} vs ${meshEnt.name}`);
      const res = await jobApi(jid, 0, 0.8).computeC2MDistance(meshEnt.meshId, cmpEnt.cloudId, req.params);
      await refreshCloudAfterNativeEdit(cmpEnt.id, res.cloud, res.primaryScalarField, `C2M distance ${cmpEnt.name}`, jobApi(jid, 0.8, 1));
      jobs.finishJob(jid, res.elapsedMs);
      scene.log(
        'ok',
        `C2M (${req.params.signedDistance ? 'Signed' : 'Unsigned'}) done in ${res.elapsedMs.toFixed(1)} ms: min=${res.minVal.toFixed(5)}, max=${res.maxVal.toFixed(5)}, RMS=${res.rms.toFixed(5)} m`,
        { title: `Distances ready on ${cmpEnt.name}`, message: `From ${res.minVal.toFixed(4)} m to ${res.maxVal.toFixed(4)} m` }
      );
      return res;
    }
    const c1 = entities[req.cloud1EntityId];
    const c2 = entities[req.cloud2EntityId];
    if (!c1?.cloudId || !c2?.cloudId) return null;
    jid = jobs.startJob('M3C2 Distance', `${c1.name} vs ${c2.name}`);
    const res = await jobApi(jid, 0, 0.8).computeM3C2Distance(c1.cloudId, c2.cloudId, req.params);
    await refreshCloudAfterNativeEdit(c1.id, res.cloud, res.primaryScalarField, `M3C2 distance ${c1.name}`, jobApi(jid, 0.8, 1));
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `M3C2 done in ${res.elapsedMs.toFixed(1)} ms (${res.validCount.toLocaleString()} valid): mean=${res.mean.toFixed(5)} m, std=${res.stdDev.toFixed(5)} m (added ${res.scalarFieldsAdded.join(', ')})`,
      { title: `Distances ready on ${c1.name}`, message: `Average ${res.mean.toFixed(4)} m over ${res.validCount.toLocaleString()} points` }
    );
    return res;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (jid !== null) useJobStore.getState().failJob(jid, msg);
    useSceneStore.getState().log('error', `Comparison failed: ${msg}`);
    return null;
  }
}
