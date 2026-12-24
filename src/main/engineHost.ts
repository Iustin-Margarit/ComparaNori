/**
 * Supervises the native host utilityProcess (ADR-0001): spawn, readiness, path grants,
 * renderer port wiring, and crash restart. Main never loads cnori_native.node itself.
 *
 * Invariants:
 *  - A grant ack belongs to one specific host process. If that process dies, its pending acks are
 *    REJECTED (never resolved), so nobody mistakes a lost grant for a delivered one.
 *  - Messages for a starting host are only sent to that exact process (no stale startup can post
 *    into a newer one).
 *  - Every engine start has a `generation`. The port handed to renderers and the `restarted`
 *    event carry it, so the renderer acts on `restarted` only once it holds the new port.
 *  - Every engine start hands out ids from a range of its own (`idBaseOf`): an item that outlived a
 *    crash can only be "not found", never another file's data.
 */
import { MessageChannelMain, utilityProcess, type UtilityProcess, type WebContents } from 'electron';
import path from 'node:path';
import type { NativeSystemInfo } from '@shared/ipc';
import { grantKey } from '@shared/grantKey';
import { removePartialExports } from './leftovers';
import {
  ENGINE_IPC,
  type EngineEvent,
  type HostControlReply,
  type HostControlRequest,
  type PathMode,
} from '@shared/engineProtocol';

export interface EngineReadyInfo {
  systemInfo: NativeSystemInfo;
  addonPath: string;
  pid: number;
  startupMs: number;
  generation: number;
}

const MAX_RESTARTS_PER_MINUTE = 3;

/** 12.1a: ids one engine start may use. Ids are uint32, so the ranges repeat only after 4,000 starts. */
const IDS_PER_ENGINE = 1_000_000;
export const idBaseOf = (generation: number): number => ((generation - 1) % 4_000) * IDS_PER_ENGINE;

interface PendingAck {
  child: UtilityProcess;
  resolve: () => void;
  reject: (err: Error) => void;
}

export class EngineHost {
  private child: UtilityProcess | null = null;
  private generation = 0;
  private readyInfo: EngineReadyInfo | null = null;
  private readyWaiters: Array<{ resolve: (i: EngineReadyInfo) => void; reject: (e: Error) => void }> = [];
  private readonly pendingAcks = new Map<number, PendingAck>();
  private nextReqId = 1;
  /** Every grant issued this session (deduplicated by grant key), replayed into a restarted host. */
  private readonly grantLog = new Map<string, { path: string; modes: Set<PathMode> }>();
  private readonly renderers = new Set<WebContents>();
  private restartTimes: number[] = [];
  private shuttingDown = false;
  /** 12.1b: calls of the current host that are writing a file. */
  private writing = 0;
  private writingDone: Array<() => void> = [];
  /** Terminal: a fatal host report, or the restart limit was hit. whenReady() rejects from then on. */
  private terminalError: string | null = null;

  constructor(
    private readonly entryPath: string,
    private readonly onFatal: (error: string) => void,
    /** Extra environment for the host (H-27b3: CNORI_CACHE_DIR). */
    private readonly extraEnv: Record<string, string> = {}
  ) {}

  start(restartReason: string | null = null): void {
    const t0 = performance.now();
    const generation = ++this.generation;
    this.readyInfo = null;
    const child = utilityProcess.fork(this.entryPath, [], {
      serviceName: 'ComparaNori Native Engine',
      stdio: 'inherit',
      env: {
        ...process.env,
        ...this.extraEnv,
        CNORI_RESOURCES_PATH: process.resourcesPath ?? '',
        CNORI_ID_BASE: String(idBaseOf(generation)),
      },
    });
    this.child = child;
    this.setWriting(0);
    // `pid` is undefined again by the time 'exit' is delivered.
    let pid: number | undefined;
    child.on('spawn', () => (pid = child.pid));

    child.on('message', (msg: HostControlReply) => {
      switch (msg?.kind) {
        case 'ready':
          void this.finishStartup(
            {
              systemInfo: msg.systemInfo,
              addonPath: msg.addonPath,
              pid: msg.pid,
              startupMs: performance.now() - t0,
              generation,
            },
            restartReason,
            child
          );
          break;
        case 'ack': {
          const ack = this.pendingAcks.get(msg.reqId);
          if (ack && ack.child === child) {
            this.pendingAcks.delete(msg.reqId);
            ack.resolve();
          }
          break;
        }
        case 'writing':
          if (this.child === child) this.setWriting(msg.active);
          break;
        case 'fatal':
          this.rejectAcksOf(child, msg.error);
          this.setTerminal(msg.error);
          this.onFatal(msg.error);
          break;
        default:
          break;
      }
    });

    child.on('exit', (code) => {
      this.rejectAcksOf(child, `Native engine exited (code ${code}) before acknowledging`);
      if (this.child !== child) return;
      this.child = null;
      this.readyInfo = null;
      this.setWriting(0);
      if (pid) removePartialExports(this.writeDirs(), pid);
      if (this.shuttingDown || this.terminalError) return;
      this.handleUnexpectedExit(code);
    });
  }

  private setWriting(active: number): void {
    this.writing = active;
    if (active === 0) for (const done of this.writingDone.splice(0)) done();
  }

  /** The folders of every file the engine was allowed to write this session. */
  private writeDirs(): string[] {
    return [...this.grantLog.values()].filter((g) => g.modes.has('write')).map((g) => path.dirname(g.path));
  }

  /** True while the engine is writing a file. */
  get isWriting(): boolean {
    return this.writing > 0;
  }

  /** 12.1b: cancels every file being written; resolves when they are gone, or after `limitMs`. */
  async stopWriting(limitMs: number): Promise<void> {
    if (!this.child || !this.postTo(this.child, { kind: 'stop-writing' }) || !this.isWriting) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([
      new Promise<void>((resolve) => this.writingDone.push(resolve)),
      new Promise<void>((resolve) => (timer = setTimeout(resolve, limitMs))),
    ]);
    clearTimeout(timer);
  }

  private rejectAcksOf(child: UtilityProcess, reason: string): void {
    for (const [reqId, ack] of this.pendingAcks) {
      if (ack.child !== child) continue;
      this.pendingAcks.delete(reqId);
      ack.reject(new Error(reason));
    }
  }

  private setTerminal(reason: string): void {
    this.terminalError = reason;
    for (const w of this.readyWaiters.splice(0)) w.reject(new Error(reason));
  }

  private handleUnexpectedExit(code: number): void {
    const now = Date.now();
    this.restartTimes = this.restartTimes.filter((t) => now - t < 60_000);
    const reason = `Native engine exited unexpectedly (code ${code}).`;
    console.error(`[ComparaNori] ${reason}`);
    if (this.restartTimes.length >= MAX_RESTARTS_PER_MINUTE) {
      const msg = `${reason} Restart limit reached; please restart ComparaNori.`;
      this.setTerminal(msg);
      this.broadcast({ type: 'unavailable', reason: msg });
      return;
    }
    this.restartTimes.push(now);
    this.start(`${reason} Data loaded before the crash must be reopened.`);
  }

  /**
   * Runs once per (re)start when the host reports ready: replay grants into THIS host first (so no
   * renderer request can reach a host that lacks them), then give every known renderer a port —
   * including pages that finished loading before the engine was ready — then release waiters.
   */
  private async finishStartup(
    info: EngineReadyInfo,
    restartReason: string | null,
    child: UtilityProcess
  ): Promise<void> {
    try {
      for (const g of this.grantLog.values()) {
        for (const mode of g.modes) await this.sendGrant(child, g.path, mode);
      }
    } catch (err) {
      console.error('[ComparaNori] Replaying file grants into the engine failed:', err);
      return; // this host died; its exit handler takes over
    }
    if (this.child !== child) return; // superseded by a newer host
    this.readyInfo = info;
    for (const wc of this.renderers) this.attachRenderer(wc);
    for (const w of this.readyWaiters.splice(0)) w.resolve(info);
    if (restartReason) this.broadcast({ type: 'restarted', reason: restartReason, generation: info.generation });
  }

  whenReady(): Promise<EngineReadyInfo> {
    if (this.terminalError) return Promise.reject(new Error(this.terminalError));
    if (this.readyInfo) return Promise.resolve(this.readyInfo);
    return new Promise((resolve, reject) => this.readyWaiters.push({ resolve, reject }));
  }

  /**
   * Posts to one specific host. A host whose control channel throws is broken: it stops counting as
   * ready (so whenReady() waits for its exit and the normal restart instead of resolving at once,
   * which would let callers retry in a tight microtask loop) and is killed to make that exit happen.
   */
  private postTo(child: UtilityProcess, msg: HostControlRequest, transfer?: Electron.MessagePortMain[]): boolean {
    try {
      child.postMessage(msg, transfer);
      return true;
    } catch (err) {
      console.error('[ComparaNori] Native engine control channel failed; restarting it:', err);
      if (this.child === child) this.readyInfo = null;
      try {
        child.kill();
      } catch {
        // already gone; 'exit' follows
      }
      return false;
    }
  }

  private sendGrant(child: UtilityProcess, p: string, mode: PathMode): Promise<void> {
    const reqId = this.nextReqId++;
    return new Promise<void>((resolve, reject) => {
      this.pendingAcks.set(reqId, { child, resolve, reject });
      if (!this.postTo(child, { kind: 'grant', reqId, path: p, mode })) {
        this.pendingAcks.delete(reqId);
        reject(new Error('Native engine control channel failed'));
      }
    });
  }

  /**
   * Authorizes the host to read or write `paths`. Resolves only after the CURRENT host acknowledged,
   * so a renderer request using the path (on a different port) can never overtake the grant. If the
   * host dies mid-grant, waits for the restarted host (which replays the grant log, including these
   * paths, before it is ready) — or rejects if the engine became unavailable.
   */
  async grant(paths: string[], mode: PathMode): Promise<void> {
    const valid = paths.filter((p) => typeof p === 'string' && p.length > 0 && path.isAbsolute(p));
    for (const p of valid) {
      const key = grantKey(p);
      const entry = this.grantLog.get(key);
      if (entry) entry.modes.add(mode);
      else this.grantLog.set(key, { path: p, modes: new Set([mode]) });
    }
    if (valid.length === 0) return;
    for (;;) {
      await this.whenReady();
      const child = this.child;
      // child === null only together with readyInfo === null (exit/stop/broken channel), so the next
      // whenReady() waits for a restart (or rejects when terminal) — this cannot spin.
      if (!child) continue;
      try {
        for (const p of valid) await this.sendGrant(child, p, mode);
        return;
      } catch {
        // Host died mid-grant: loop. The restarted host gets these paths by replay.
      }
    }
  }

  /** Gives `wc` a fresh direct MessagePort to the host (called on every page load). */
  attachRenderer(wc: WebContents): void {
    if (!this.renderers.has(wc)) {
      this.renderers.add(wc);
      wc.once('destroyed', () => this.renderers.delete(wc));
    }
    const child = this.child;
    if (!child || !this.readyInfo || wc.isDestroyed()) return; // attached by finishStartup()
    const generation = this.readyInfo.generation;
    const { port1, port2 } = new MessageChannelMain();
    if (!this.postTo(child, { kind: 'attach-renderer' }, [port1])) return; // re-attached after restart
    wc.postMessage(ENGINE_IPC.PORT, { generation }, [port2]);
  }

  private broadcast(ev: EngineEvent): void {
    for (const wc of this.renderers) {
      if (!wc.isDestroyed()) wc.send(ENGINE_IPC.EVENT, ev);
    }
  }

  stop(): void {
    this.shuttingDown = true;
    const child = this.child;
    this.child = null;
    this.readyInfo = null;
    this.setTerminal('Native engine stopped');
    if (child) {
      this.rejectAcksOf(child, 'Native engine stopped');
      const pid = child.pid;
      child.kill();
      // Only a writer that did not stop in time (or an app ended without closing its window) left one.
      if (this.isWriting && pid) removePartialExports(this.writeDirs(), pid);
    }
  }
}
