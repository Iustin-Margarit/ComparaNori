/** H-02/H-03 renderer engine client: job binding, progress range mapping, queueing, reconnect. */
import { describe, it, expect } from 'vitest';
import { MessageChannel, type MessagePort } from 'node:worker_threads';
import { EngineClient, createCnoriApi, type EnginePortLike } from '../src/ui/engineClient';
import type { EngineEvent, EngineReply, EngineRequest, ShellApi } from '../src/shared/engineProtocol';

/** Wraps a node MessagePort as the DOM-style port the client expects. */
function asPortLike(port: MessagePort): EnginePortLike {
  const like: EnginePortLike = {
    onmessage: null,
    postMessage: (msg) => port.postMessage(msg),
    start: () => port.start(),
    close: () => port.close(),
  };
  port.on('message', (data) => like.onmessage?.({ data }));
  return like;
}

/** Fake engine: records requests, lets the test reply. */
function fakeEngine() {
  const { port1, port2 } = new MessageChannel();
  const requests: EngineRequest[] = [];
  const waiters: Array<() => void> = [];
  port2.on('message', (msg: EngineRequest) => {
    requests.push(msg);
    waiters.splice(0).forEach((w) => w());
  });
  return {
    clientPort: asPortLike(port1),
    requests,
    reply: (msg: EngineReply) => port2.postMessage(msg),
    nextRequest: () =>
      new Promise<EngineRequest>((resolve) => {
        const n = requests.length;
        const check = () => (requests.length > n ? resolve(requests[n]) : waiters.push(check));
        check();
      }),
    close: () => port2.close(),
  };
}

describe('EngineClient (renderer side of ADR-0001)', () => {
  it('queues calls until the engine port arrives, then resolves results', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    const pending = client.call('listClouds', []);
    expect(client.connected).toBe(false);
    client.attachPort(engine.clientPort);
    const req = await engine.nextRequest();
    expect(req).toMatchObject({ kind: 'call', method: 'listClouds', args: [] });
    engine.reply({ kind: 'result', rpcId: (req as { rpcId: number }).rpcId, ok: true, value: [] });
    await expect(pending).resolves.toEqual([]);
    engine.close();
  });

  it('binds only the next synchronous call to a UI job and maps progress into [from, to]', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    const events: Array<[string, unknown]> = [];
    client.onJobEvent((id, ev) => events.push([id, ev]));

    client.bindNextCall('job-7', 0.6, 1);
    const p1 = client.call('buildOctree', [1, {}]);
    const p2 = client.call('listClouds', []); // not bound: binding is single-use
    const r1 = (await engine.nextRequest()) as Extract<EngineRequest, { kind: 'call' }>;
    const r2 = (await engine.nextRequest()) as Extract<EngineRequest, { kind: 'call' }>;
    expect(r1.uiJobId).toBe('job-7');
    expect(r2.uiJobId).toBeUndefined();

    engine.reply({ kind: 'job', rpcId: r1.rpcId, uiJobId: 'job-7', event: { type: 'progress', progress: 0.5, stage: 'Sorting' } });
    engine.reply({ kind: 'result', rpcId: r1.rpcId, ok: true, value: { ok: 1 } });
    engine.reply({ kind: 'result', rpcId: r2.rpcId, ok: true, value: [] });
    await Promise.all([p1, p2]);
    expect(events).toEqual([['job-7', { type: 'progress', progress: 0.8, stage: 'Sorting' }]]);
    engine.close();
  });

  it('expires an unused binding at the next microtask (no leaking into later calls)', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    client.bindNextCall('job-stale');
    await Promise.resolve();
    void client.call('listClouds', []);
    const req = (await engine.nextRequest()) as Extract<EngineRequest, { kind: 'call' }>;
    expect(req.uiJobId).toBeUndefined();
    engine.close();
  });

  it('sends cancel requests and surfaces errors as rejected promises', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    const cancelled = client.cancelJob('job-9');
    const req = await engine.nextRequest();
    expect(req).toMatchObject({ kind: 'cancel', uiJobId: 'job-9' });
    engine.reply({ kind: 'result', rpcId: (req as { rpcId: number }).rpcId, ok: true, value: true });
    await expect(cancelled).resolves.toBe(true);

    const failing = client.call('cloneCloud', [42]);
    const r = (await engine.nextRequest()) as { rpcId: number };
    engine.reply({ kind: 'result', rpcId: r.rpcId, ok: false, error: 'Cloud ID not found' });
    await expect(failing).rejects.toThrow('Cloud ID not found');
    engine.close();
  });

  it('rejects in-flight calls when the engine port is replaced (engine restart)', async () => {
    const client = new EngineClient();
    const first = fakeEngine();
    client.attachPort(first.clientPort);
    const lost = client.call('runCsf', [1]);
    await first.nextRequest();
    const second = fakeEngine();
    client.attachPort(second.clientPort);
    await expect(lost).rejects.toThrow(/engine-restarted/);
    expect(client.inFlight).toBe(0);
    first.close();
    second.close();
  });

  it('omits trailing undefined optional arguments', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    void client.call('getCloudPreview', [3, undefined]);
    const req = (await engine.nextRequest()) as Extract<EngineRequest, { kind: 'call' }>;
    expect(req.args).toEqual([3]);
    engine.close();
  });

  it('drops job events that arrive after their call settled (late native progress)', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    const events: unknown[] = [];
    client.onJobEvent((_id, ev) => events.push(ev));
    client.bindNextCall('job-late', 0, 0.5);
    const p = client.call('runCsf', [1]);
    const r = (await engine.nextRequest()) as { rpcId: number };
    engine.reply({ kind: 'result', rpcId: r.rpcId, ok: true, value: 1 });
    engine.reply({ kind: 'job', rpcId: r.rpcId, uiJobId: 'job-late', event: { type: 'progress', progress: 0.9, stage: 'x' } });
    await p;
    await new Promise((res) => setTimeout(res, 10));
    expect(events).toEqual([]);
    engine.close();
  });

  it('fails in-flight and future calls once the engine is unavailable', async () => {
    const client = new EngineClient();
    const engine = fakeEngine();
    client.attachPort(engine.clientPort);
    const inflight = client.call('runCsf', [1]);
    await engine.nextRequest();
    client.markUnavailable('Restart limit reached');
    await expect(inflight).rejects.toThrow(/\[engine-unavailable\] Restart limit/);
    await expect(client.call('listClouds', [])).rejects.toThrow(/engine-unavailable/);
    await expect(client.cancelJob('j')).rejects.toThrow(/engine-unavailable/);
    expect(client.inFlight).toBe(0);
    engine.close();
  });

  it("delivers 'restarted' only after the new engine port is attached", async () => {
    let emit: (ev: EngineEvent) => void = () => {};
    const shell = {
      onEngineEvent: (cb: (ev: EngineEvent) => void) => {
        emit = cb;
        return () => {};
      },
    } as unknown as ShellApi;
    const client = new EngineClient();
    const api = createCnoriApi(shell, client);
    const first = fakeEngine();
    client.attachPort(first.clientPort, 1);
    const seen: string[] = [];
    api.onEngineEvent((ev) => seen.push(`${ev.type}:${client.connected}`));

    emit({ type: 'restarted', reason: 'crash', generation: 2 }); // event overtook the port
    expect(seen).toEqual([]);
    const second = fakeEngine();
    client.attachPort(second.clientPort, 2);
    expect(seen).toEqual(['restarted:true']);

    emit({ type: 'restarted', reason: 'crash', generation: 2 }); // port already there: immediate
    expect(seen).toHaveLength(2);
    first.close();
    second.close();
  });

  function shellWithEmitter() {
    const listeners = new Set<(ev: EngineEvent) => void>();
    const shell = {
      onEngineEvent: (cb: (ev: EngineEvent) => void) => {
        listeners.add(cb);
        return () => listeners.delete(cb);
      },
    } as unknown as ShellApi;
    return { shell, emit: (ev: EngineEvent) => listeners.forEach((l) => l(ev)) };
  }

  it("never revives after 'unavailable': a late port is closed and a queued 'restarted' is dropped", async () => {
    const { shell, emit } = shellWithEmitter();
    const client = new EngineClient();
    const api = createCnoriApi(shell, client);
    const g1 = fakeEngine();
    client.attachPort(g1.clientPort, 1);
    const seen: string[] = [];
    api.onEngineEvent((ev) => seen.push(ev.type));

    emit({ type: 'restarted', reason: 'crash', generation: 2 }); // queued: port 2 still in flight
    client.markUnavailable('Restart limit reached');
    emit({ type: 'unavailable', reason: 'Restart limit reached' });
    const g2 = fakeEngine();
    let closed = false;
    const late = { ...g2.clientPort, close: () => (closed = true) };
    client.attachPort(late, 2); // PORT(2) macrotask arrives last
    expect(client.connected).toBe(false);
    expect(closed).toBe(true);
    expect(seen).toEqual(['unavailable']);
    await expect(client.call('listClouds', [])).rejects.toThrow(/engine-unavailable/);
    g1.close();
    g2.close();
  });

  it("does not deliver a queued 'restarted' after the listener unsubscribed", () => {
    const { shell, emit } = shellWithEmitter();
    const client = new EngineClient();
    const api = createCnoriApi(shell, client);
    const g1 = fakeEngine();
    client.attachPort(g1.clientPort, 1);
    const seen: unknown[] = [];
    const off = api.onEngineEvent((ev) => seen.push(ev));
    emit({ type: 'restarted', reason: 'crash', generation: 2 });
    off();
    const g2 = fakeEngine();
    client.attachPort(g2.clientPort, 2);
    expect(seen).toEqual([]);
    g1.close();
    g2.close();
  });

  it("delivers queued 'restarted' notifications in arrival order (FIFO)", () => {
    const { shell, emit } = shellWithEmitter();
    const client = new EngineClient();
    const api = createCnoriApi(shell, client);
    const g1 = fakeEngine();
    client.attachPort(g1.clientPort, 1);
    const order: string[] = [];
    api.onEngineEvent((ev) => order.push(`a:${ev.reason}`));
    api.onEngineEvent((ev) => order.push(`b:${ev.reason}`));
    emit({ type: 'restarted', reason: 'first', generation: 2 });
    emit({ type: 'restarted', reason: 'second', generation: 3 });
    const g3 = fakeEngine();
    client.attachPort(g3.clientPort, 3);
    expect(order).toEqual(['a:first', 'b:first', 'a:second', 'b:second']);
    g1.close();
    g3.close();
  });

  it('ignores a port from an older engine generation than the one it holds', async () => {
    const client = new EngineClient();
    const g3 = fakeEngine();
    client.attachPort(g3.clientPort, 3);
    const stale = fakeEngine();
    let closed = false;
    client.attachPort({ ...stale.clientPort, close: () => (closed = true) }, 2);
    expect(closed).toBe(true);
    void client.call('listClouds', []);
    const req = await g3.nextRequest(); // still talking to generation 3
    expect(req).toMatchObject({ kind: 'call', method: 'listClouds' });
    g3.close();
    stale.close();
  });
});
