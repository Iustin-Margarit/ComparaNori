import type { CnoriBridgeApi } from '@shared/ipc';
import type { EngineMethod } from '@shared/engineProtocol';
import { recordJobResult } from '@ui/stores/nativeResources';

export type EngineApi = Pick<CnoriBridgeApi, EngineMethod>;

/**
 * Engine API whose calls are bound to UI job `jobId` (H-02 / H-03): the call becomes cancellable
 * from the Jobs panel and its native progress is mapped into [from, to] of the job's bar.
 *
 *   const loaded = await jobApi(jid, 0, 0.6).loadCloud(path);
 *   const oct = await jobApi(jid, 0.6, 1).buildOctree(loaded.clouds[0].id);
 *
 * BL-035: every result is also reported to the native-resource collector, which releases the
 * clouds, octrees and meshes the job created but did not mount by the time it finished or failed.
 * Mount what you keep before calling `finishJob` / `failJob`.
 */
export function jobApi(jobId: string, from = 0, to = 1): EngineApi {
  return new Proxy({} as EngineApi, {
    get(_target, method: string | symbol) {
      if (typeof method !== 'string') return undefined;
      return (...args: unknown[]) => {
        const api = window.cnori as unknown as Record<string, (...a: unknown[]) => unknown>;
        window.cnori.bindNextCall(jobId, from, to);
        const result = api[method](...args);
        // Registered before the caller's own `await`, so the objects are recorded before the job
        // can end. Rejections stay the caller's to handle.
        if (result && typeof (result as PromiseLike<unknown>).then === 'function') {
          (result as PromiseLike<unknown>).then(
            (value) => recordJobResult(jobId, method, value),
            () => {}
          );
        }
        return result;
      };
    },
  });
}
