/**
 * H-09 (review): the native cache budget lives in the engine process, so a restarted engine
 * starts again from its 1 GiB default. Send the budget now and again after every restart.
 */
import type { CnoriBridgeApi } from '@shared/ipc';

type BudgetApi = Pick<CnoriBridgeApi, 'setCacheBudget' | 'onEngineEvent'>;

/** Applies `bytes` as the engine cache budget and keeps it applied; returns the unsubscribe. */
export function keepEngineCacheBudget(api: BudgetApi, bytes: number): () => void {
  const send = (): void => {
    void api.setCacheBudget(bytes).catch((e: unknown) => {
      console.warn('setCacheBudget failed', e);
    });
  };
  send();
  return api.onEngineEvent((ev) => {
    if (ev.type === 'restarted') send();
  });
}
