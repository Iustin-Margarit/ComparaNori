/**
 * Renderer-side native engine client (ADR-0001, H-02/H-03).
 *
 * Talks to the native host over a direct MessagePort (one structured-clone copy per message,
 * nothing relayed through main or the preload). Builds the full `window.cnori` API by combining
 * the preload's shell API with RPC stubs for every engine method, plus job binding:
 *
 *   window.cnori.bindNextCall(jobId, 0, 0.6);          // progress of the next call -> 0..60 %
 *   const res = await window.cnori.loadCloud(path);     // cancellable via cancelJob(jobId)
 */
import type { CnoriBridgeApi } from '@shared/ipc';
import {
  ENGINE_METHODS,
  ENGINE_PORT_WINDOW_MESSAGE,
  ENGINE_RESTARTED_ERROR_PREFIX,
  ENGINE_UNAVAILABLE_ERROR_PREFIX,
  SHELL_METHODS,
  type EngineEvent,
  type EngineMethod,
  type EnginePortMessage,
  type EngineReply,
  type EngineRequest,
  type JobEvent,
  type ShellApi,
} from '@shared/engineProtocol';

/** Minimal MessagePort surface (DOM MessagePort in the app, node MessagePort in tests). */
export interface EnginePortLike {
  postMessage(msg: EngineRequest): void;
  onmessage: ((ev: { data: unknown }) => void) | null;
  start(): void;
  close(): void;
}

interface PendingCall {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
  uiJobId?: string;
  from: number;
  to: number;
}

type JobListener = (uiJobId: string, ev: JobEvent) => void;

export class EngineClient {
  private port: EnginePortLike | null = null;
  private readonly queue: EngineRequest[] = [];
  private readonly pending = new Map<number, PendingCall>();
  private nextRpcId = 1;
  private bound: { uiJobId: string; from: number; to: number } | null = null;
  private readonly jobListeners = new Set<JobListener>();
  private portGeneration = 0;
  private readonly generationWaiters: Array<{ generation: number; run: () => void }> = [];
  private unavailableReason: string | null = null;

  /**
   * Attaches (or replaces, after an engine restart / reload) the engine port. `generation` is the
   * engine start the port belongs to (see EngineHost); restart notifications wait for it.
   */
  attachPort(port: EnginePortLike, generation = 0): void {
    // A port that arrives after the engine was declared unavailable, or that belongs to an older
    // engine start than the one we already hold, is dead on arrival: never adopt it.
    if (this.unavailableReason !== null || generation < this.portGeneration) {
      port.close();
      return;
    }
    if (this.port) {
      this.port.onmessage = null;
      this.port.close();
      this.failAll(`${ENGINE_RESTARTED_ERROR_PREFIX}Native engine connection was reset; the request was lost.`);
    }
    this.port = port;
    port.onmessage = (ev) => this.onReply(ev.data as EngineReply);
    port.start();
    for (const req of this.queue.splice(0)) port.postMessage(req);
    this.portGeneration = generation;
    // FIFO: listeners run in the order their events arrived.
    const due = this.generationWaiters.filter((w) => w.generation <= generation);
    if (due.length > 0) {
      const rest = this.generationWaiters.filter((w) => w.generation > generation);
      this.generationWaiters.splice(0, this.generationWaiters.length, ...rest);
      for (const w of due) w.run();
    }
  }

  /**
   * Runs `fn` once a port of at least `generation` is attached (immediately if it already is).
   * Never runs once the engine is unavailable. Returns a function that drops the pending run.
   */
  whenPortGeneration(generation: number, fn: () => void): () => void {
    if (this.unavailableReason !== null) return () => {};
    if (generation <= this.portGeneration) {
      fn();
      return () => {};
    }
    const waiter = { generation, run: fn };
    this.generationWaiters.push(waiter);
    return () => {
      const i = this.generationWaiters.indexOf(waiter);
      if (i >= 0) this.generationWaiters.splice(i, 1);
    };
  }

  /** The engine is gone for good: fail everything in flight and every future call. */
  markUnavailable(reason: string): void {
    this.unavailableReason = reason;
    this.generationWaiters.length = 0; // a pending 'restarted' must not fire after 'unavailable'
    if (this.port) {
      this.port.onmessage = null;
      this.port.close();
      this.port = null;
    }
    this.failAll(`${ENGINE_UNAVAILABLE_ERROR_PREFIX}${reason}`);
  }

  get connected(): boolean {
    return this.port !== null;
  }

  get inFlight(): number {
    return this.pending.size;
  }

  bindNextCall(uiJobId: string, from = 0, to = 1): void {
    const binding = { uiJobId, from: clamp01(from), to: clamp01(Math.max(from, to)) };
    this.bound = binding;
    // A binding is only valid for a call issued synchronously after it.
    queueMicrotask(() => {
      if (this.bound === binding) this.bound = null;
    });
  }

  call(method: EngineMethod, args: unknown[]): Promise<unknown> {
    const rpcId = this.nextRpcId++;
    const job = this.bound;
    this.bound = null;
    return new Promise((resolve, reject) => {
      this.pending.set(rpcId, { resolve, reject, uiJobId: job?.uiJobId, from: job?.from ?? 0, to: job?.to ?? 1 });
      this.send({ kind: 'call', rpcId, method, args: trimTrailingUndefined(args), uiJobId: job?.uiJobId });
    });
  }

  cancelJob(uiJobId: string): Promise<boolean> {
    const rpcId = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      this.pending.set(rpcId, { resolve: (v) => resolve(v === true), reject, from: 0, to: 1 });
      this.send({ kind: 'cancel', rpcId, uiJobId });
    });
  }

  onJobEvent(cb: JobListener): () => void {
    this.jobListeners.add(cb);
    return () => {
      this.jobListeners.delete(cb);
    };
  }

  private send(req: EngineRequest): void {
    if (this.unavailableReason !== null) {
      const p = this.pending.get(req.rpcId);
      this.pending.delete(req.rpcId);
      p?.reject(new Error(`${ENGINE_UNAVAILABLE_ERROR_PREFIX}${this.unavailableReason}`));
      return;
    }
    if (this.port) this.port.postMessage(req);
    else this.queue.push(req);
  }

  private onReply(msg: EngineReply): void {
    if (msg.kind === 'job') {
      const p = this.pending.get(msg.rpcId);
      // Events for a call that already settled (late native progress) are stale: drop them rather
      // than report an unmapped 0..1 value for a multi-step job.
      if (!p) return;
      let ev = msg.event;
      if (ev.type === 'progress') {
        ev = { ...ev, progress: p.from + (p.to - p.from) * clamp01(ev.progress) };
      }
      for (const l of this.jobListeners) l(msg.uiJobId, ev);
      return;
    }
    const p = this.pending.get(msg.rpcId);
    if (!p) return;
    this.pending.delete(msg.rpcId);
    if (msg.ok) p.resolve(msg.value);
    else p.reject(new Error(msg.error));
  }

  private failAll(message: string): void {
    const calls = [...this.pending.values()];
    this.pending.clear();
    this.queue.length = 0;
    for (const p of calls) p.reject(new Error(message));
  }
}

function clamp01(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
}

/** Optional trailing args are omitted rather than sent as `undefined` (keeps native arity checks happy). */
function trimTrailingUndefined(args: unknown[]): unknown[] {
  let n = args.length;
  while (n > 0 && args[n - 1] === undefined) n--;
  return n === args.length ? args : args.slice(0, n);
}

/** Builds `window.cnori` from the preload shell + an EngineClient listening for the engine port. */
export function createCnoriApi(shell: ShellApi, client: EngineClient): CnoriBridgeApi {
  const api: Record<string, unknown> = {};
  for (const m of SHELL_METHODS) {
    const fn = shell[m] as (...a: unknown[]) => unknown;
    api[m] = (...a: unknown[]) => fn(...a);
  }
  for (const m of ENGINE_METHODS) {
    api[m] = (...a: unknown[]) => client.call(m, a);
  }
  api.bindNextCall = (uiJobId: string, from?: number, to?: number) => client.bindNextCall(uiJobId, from, to);
  api.cancelJob = (uiJobId: string) => client.cancelJob(uiJobId);
  api.onJobEvent = (cb: JobListener) => client.onJobEvent(cb);
  // 'restarted' is delivered only once the new engine port is attached, so a listener that
  // immediately calls the engine reaches the new process, not the dead one.
  api.onEngineEvent = (cb: (ev: EngineEvent) => void) => {
    const pending = new Set<() => void>();
    const unsubscribe = shell.onEngineEvent((ev) => {
      if (ev.type !== 'restarted') {
        cb(ev);
        return;
      }
      let ran = false;
      let drop: () => void = () => {};
      drop = client.whenPortGeneration(ev.generation, () => {
        ran = true;
        pending.delete(drop);
        cb(ev);
      });
      if (!ran) pending.add(drop);
    });
    return () => {
      unsubscribe();
      for (const drop of pending) drop(); // no deferred delivery after unsubscribe
      pending.clear();
    };
  };
  return api as unknown as CnoriBridgeApi;
}

function isPortMessage(data: unknown): data is EnginePortMessage {
  return (
    typeof data === 'object' &&
    data !== null &&
    (data as EnginePortMessage).type === ENGINE_PORT_WINDOW_MESSAGE &&
    typeof (data as EnginePortMessage).generation === 'number'
  );
}

export function installCnoriApi(win: Window): EngineClient {
  const client = new EngineClient();
  win.addEventListener('message', (ev: MessageEvent) => {
    // Only the preload (same window) hands over engine ports.
    if (ev.source === win && isPortMessage(ev.data) && ev.ports.length > 0) {
      client.attachPort(ev.ports[0] as unknown as EnginePortLike, ev.data.generation);
    }
  });
  win.cnoriShell.onEngineEvent((ev) => {
    if (ev.type === 'unavailable') client.markUnavailable(ev.reason);
  });
  win.cnori = createCnoriApi(win.cnoriShell, client);
  return client;
}
