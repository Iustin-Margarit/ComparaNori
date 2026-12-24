/**
 * H-01 engine supervision (src/main/engineHost.ts) with Electron mocked: startup ordering, path
 * grants awaiting acks, renderer port wiring, crash restart with grant replay, restart limit.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { EventEmitter } from 'node:events';
import path from 'node:path';
import type { HostControlRequest } from '../src/shared/engineProtocol';

class FakeChild extends EventEmitter {
  readonly posted: Array<{ msg: HostControlRequest; transfer?: unknown[] }> = [];
  autoAck = true;
  killed = false;
  throwOnPost = false;
  postMessage(msg: HostControlRequest, transfer?: unknown[]) {
    if (this.throwOnPost) throw new Error('IPC channel closed');
    this.posted.push({ msg, transfer });
    if (this.autoAck && 'reqId' in msg) queueMicrotask(() => this.emit('message', { kind: 'ack', reqId: msg.reqId }));
  }
  kill() {
    this.killed = true;
    return true;
  }
  ready(pid = 1) {
    this.emit('message', { kind: 'ready', systemInfo: { addonVersion: 'test' }, addonPath: 'x.node', pid });
  }
  grants() {
    return this.posted.flatMap((p) => (p.msg.kind === 'grant' ? [`${p.msg.mode}:${p.msg.path}`] : []));
  }
  attaches() {
    return this.posted.filter((p) => p.msg.kind === 'attach-renderer').length;
  }
}

const forked: FakeChild[] = [];

vi.mock('electron', () => ({
  utilityProcess: {
    fork: vi.fn(() => {
      const c = new FakeChild();
      forked.push(c);
      return c;
    }),
  },
  MessageChannelMain: class {
    port1 = { id: 'port1' };
    port2 = { id: 'port2' };
  },
}));

class FakeWebContents extends EventEmitter {
  readonly ports: unknown[][] = [];
  readonly portMessages: unknown[] = [];
  readonly events: unknown[] = [];
  destroyed = false;
  isDestroyed() {
    return this.destroyed;
  }
  postMessage(_channel: string, msg: unknown, ports: unknown[]) {
    this.ports.push(ports);
    this.portMessages.push(msg);
  }
  send(_channel: string, ev: unknown) {
    this.events.push(ev);
  }
}

const flush = async () => {
  for (let i = 0; i < 10; i++) await Promise.resolve();
};

const abs = (name: string) => path.resolve('/data', name);

describe('EngineHost supervision (ADR-0001 §4a, §6)', () => {
  beforeEach(() => {
    forked.length = 0;
    vi.spyOn(console, 'error').mockImplementation(() => {});
  });

  it('attaches a renderer that loaded BEFORE the engine became ready', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    const wc = new FakeWebContents();
    host.attachRenderer(wc as never); // page finished loading first
    expect(wc.ports).toHaveLength(0);
    forked[0].ready();
    await flush();
    expect(forked[0].attaches()).toBe(1);
    expect(wc.ports).toHaveLength(1);
    host.stop();
  });

  it('grant() resolves only after the host acks, and ignores relative paths', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    forked[0].autoAck = false;
    let done = false;
    const p = host.grant([abs('a.las'), 'relative.las'], 'read').then(() => (done = true));
    await flush();
    expect(done).toBe(false);
    expect(forked[0].grants()).toEqual([`read:${abs('a.las')}`]);
    const req = forked[0].posted.at(-1)!.msg as { reqId: number };
    forked[0].emit('message', { kind: 'ack', reqId: req.reqId });
    await p;
    expect(done).toBe(true);
    host.stop();
  });

  it('restarts a crashed engine, replays grants before re-attaching renderers, and notifies them', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    const wc = new FakeWebContents();
    host.attachRenderer(wc as never);
    await host.grant([abs('in.las')], 'read');
    await host.grant([abs('in.las')], 'read'); // duplicate grants are not replayed twice
    await host.grant([abs('out.ply')], 'write');

    forked[0].emit('exit', 139);
    expect(forked).toHaveLength(2);
    forked[1].ready(2);
    await flush();
    const order = forked[1].posted.map((p) => p.msg.kind);
    expect(order).toEqual(['grant', 'grant', 'attach-renderer']);
    expect(forked[1].grants()).toEqual([`read:${abs('in.las')}`, `write:${abs('out.ply')}`]);
    expect(wc.ports).toHaveLength(2);
    expect(wc.portMessages).toEqual([{ generation: 1 }, { generation: 2 }]);
    expect(wc.events).toEqual([expect.objectContaining({ type: 'restarted', generation: 2 })]);
    host.stop();
  });

  it('a host that dies mid-replay does not leak grants into its successor before it is ready', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    await host.grant([abs('a.las'), abs('b.las')], 'read');

    forked[0].emit('exit', 1); // -> host #2
    forked[1].autoAck = false;
    forked[1].ready();
    await flush();
    expect(forked[1].grants()).toEqual([`read:${abs('a.las')}`]); // first replay grant in flight
    forked[1].emit('exit', 1); // dies mid-replay -> host #3
    await flush();
    expect(forked).toHaveLength(3);
    expect(forked[2].posted).toHaveLength(0); // nothing sent before #3 reports ready
    forked[2].ready();
    await flush();
    expect(forked[2].grants()).toEqual([`read:${abs('a.las')}`, `read:${abs('b.las')}`]);
    host.stop();
  });

  it('12.1a: a restarted engine hands out ids from a new range, so an old id names nothing', async () => {
    const { EngineHost, idBaseOf } = await import('../src/main/engineHost');
    const { utilityProcess } = await import('electron');
    expect([1, 2, 3].map(idBaseOf)).toEqual([0, 1_000_000, 2_000_000]);
    const highest = Math.max(...Array.from({ length: 9000 }, (_, i) => idBaseOf(i + 1)));
    expect(highest + 1_000_000).toBeLessThan(2 ** 32); // ids are uint32
    const host = new EngineHost('entry.js', () => {});
    vi.mocked(utilityProcess.fork).mockClear();
    host.start();
    forked.at(-1)!.emit('exit', 1);
    const bases = vi.mocked(utilityProcess.fork).mock.calls.map((c) => (c[2]?.env as Record<string, string>).CNORI_ID_BASE);
    expect(bases).toEqual(['0', '1000000']);
  });

  it('12.1b: stopWriting asks the engine to stop and waits until nothing is being written', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('entry.js', () => {});
    host.start();
    const child = forked.at(-1)!;
    child.ready();
    await flush();
    expect(host.isWriting).toBe(false);
    child.emit('message', { kind: 'writing', active: 2 });
    expect(host.isWriting).toBe(true);
    let done = false;
    const stopped = host.stopWriting(10_000).then(() => (done = true));
    expect(child.posted.at(-1)!.msg).toEqual({ kind: 'stop-writing' });
    child.emit('message', { kind: 'writing', active: 1 });
    await flush();
    expect(done).toBe(false);
    child.emit('message', { kind: 'writing', active: 0 });
    await stopped;
    // A writer that never answers does not keep the app open.
    child.emit('message', { kind: 'writing', active: 1 });
    await host.stopWriting(5);
    child.emit('exit', 1);
    expect(host.isWriting).toBe(false);
  });

  it('grant() survives a crash mid-grant: it resolves only after the restarted host has the path', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    forked[0].autoAck = false;
    let done = false;
    const p = host.grant([abs('x.las'), abs('y.las')], 'read').then(() => (done = true));
    await flush();
    forked[0].emit('exit', 1);
    await flush();
    expect(done).toBe(false); // the lost ack must not count as delivered
    forked[1].ready();
    await p;
    expect(forked[1].grants().slice(0, 2)).toEqual([`read:${abs('x.las')}`, `read:${abs('y.las')}`]);
    host.stop();
  });

  it('grant() rejects once the engine is unavailable or stopped, instead of hanging', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    for (let i = 0; i < 4; i++) {
      forked[i].ready();
      await flush();
      forked[i].emit('exit', 1);
    }
    await expect(host.grant([abs('z.las')], 'read')).rejects.toThrow(/Restart limit/);

    const host2 = new EngineHost('host.js', () => {});
    host2.start();
    forked.at(-1)!.ready();
    await flush();
    host2.stop();
    await expect(host2.grant([abs('z.las')], 'read')).rejects.toThrow(/stopped/);
  });

  it.runIf(process.platform === 'win32')('deduplicates grants by normalized key (case-insensitive on Windows)', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    await host.grant([String.raw`C:\Data\Scan.LAS`], 'read');
    await host.grant([String.raw`c:\data\scan.las`], 'read');
    forked[0].emit('exit', 1);
    forked[1].ready();
    await flush();
    expect(forked[1].grants()).toHaveLength(1);
    host.stop();
  });

  it('gives up after 3 crashes per minute and reports the engine unavailable', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    const wc = new FakeWebContents();
    host.attachRenderer(wc as never);
    for (let i = 0; i < 4; i++) {
      forked[i].ready();
      await flush();
      forked[i].emit('exit', 1);
    }
    expect(forked).toHaveLength(4);
    expect(wc.events.at(-1)).toMatchObject({ type: 'unavailable' });
    host.stop();
  });

  it('a deliberate stop() is not treated as a crash', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    host.stop();
    expect(forked[0].killed).toBe(true);
    forked[0].emit('exit', 0);
    expect(forked).toHaveLength(1);
  });

  it('a fatal host report goes to onFatal and is never restarted', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const onFatal = vi.fn();
    const host = new EngineHost('host.js', onFatal);
    host.start();
    const ready = host.whenReady();
    forked[0].emit('message', { kind: 'fatal', error: 'addon missing' });
    await expect(ready).rejects.toThrow('addon missing');
    forked[0].emit('exit', 1);
    expect(onFatal).toHaveBeenCalledWith('addon missing');
    expect(forked).toHaveLength(1);
  });

  it('a host whose control channel throws is restarted instead of spinning grant() forever', async () => {
    const { EngineHost } = await import('../src/main/engineHost');
    const host = new EngineHost('host.js', () => {});
    host.start();
    forked[0].ready();
    await flush();
    forked[0].throwOnPost = true; // pipe closing, 'exit' not delivered yet
    let done = false;
    const p = host.grant([abs('q.las')], 'read').then(() => (done = true));
    await flush();
    expect(forked[0].killed).toBe(true); // broken host is killed so 'exit' -> restart happens
    expect(done).toBe(false); // and grant() is parked on whenReady(), not looping
    forked[0].emit('exit', 1);
    forked[1].ready();
    await p;
    expect(forked[1].grants()).toContain(`read:${abs('q.las')}`);
    host.stop();
  });
});
