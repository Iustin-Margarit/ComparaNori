/** Phase 8.2: the main-process side of the AI server, against a real HTTP server on this computer. */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { AssistantService, MAX_REPLY_BYTES, type KeyVault } from '../src/main/assistant';
import { assistantProblem, checkBaseUrl } from '@shared/assistant/settings';

const vault = (available = true): KeyVault => ({
  available: () => available,
  encrypt: (t) => Buffer.from([...Buffer.from(t)].map((b) => b ^ 0x5a)),
  decrypt: (d) => Buffer.from([...d].map((b) => b ^ 0x5a)).toString(),
});
const ask = [{ role: 'user', content: 'hi' }];
const answer = (text: string) => JSON.stringify({ choices: [{ message: { content: text } }] });

let dir = '';
let file = '';
let server: http.Server;
let base = '';
let seen: Array<{ url?: string; auth?: string; cookie?: string; body: string }> = [];
let reply: (res: http.ServerResponse) => void = () => {};

describe('8.2 AI server service', () => {
  beforeEach(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-assistant-'));
    file = path.join(dir, 'sub', 'assistant.json');
    seen = [];
    reply = (res) => res.end(answer('OK'));
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        seen.push({ url: req.url, auth: req.headers.authorization, cookie: req.headers.cookie, body });
        reply(res);
      });
    });
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });
  afterEach(async () => {
    server.closeAllConnections();
    await new Promise((r) => server.close(r));
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const make = (v = vault(), timeoutMs = 5000) => new AssistantService(file, v, fetch, timeoutMs);

  it('is off until it is set up, and sends nothing while off', async () => {
    const s = make();
    expect(await s.settings()).toEqual({ enabled: false, baseUrl: '', model: '', hasKey: false });
    await expect(s.ask(ask)).rejects.toThrow('switched off');
    await s.change({ enabled: false, baseUrl: base, model: 'm' });
    await expect(s.ask(ask)).rejects.toThrow('switched off');
    expect(seen).toEqual([]);
  });

  it('asks with the stored key, which is encrypted on disk and never given back', async () => {
    const shown = await make().change({ enabled: true, baseUrl: `${base}/chat/completions/`, model: 'm', key: 'sk-secret' });
    expect(shown).toEqual({ enabled: true, baseUrl: base, model: 'm', hasKey: true });
    expect(fs.readFileSync(file, 'utf8')).not.toContain('sk-secret');
    const later = make(); // the app was closed in between
    expect(JSON.stringify(await later.settings())).not.toContain('sk-secret');
    expect(await later.ask(ask)).toBe('OK');
    expect(seen[0]).toMatchObject({ url: '/v1/chat/completions', auth: 'Bearer sk-secret', cookie: undefined });
    expect(JSON.parse(seen[0].body)).toEqual({ model: 'm', messages: ask, stream: false });
  });

  it('keeps the key while the server stays the same, and drops it with a new server or on request', async () => {
    const s = make();
    await s.change({ enabled: true, baseUrl: base, model: 'm', key: 'sk-secret' });
    expect(await s.change({ enabled: true, baseUrl: base, model: 'other' })).toMatchObject({ hasKey: true, model: 'other' });
    expect(await s.change({ enabled: true, baseUrl: 'https://elsewhere.example/v1', model: 'm' })).toMatchObject({ hasKey: false });
    await s.change({ enabled: true, baseUrl: base, model: 'm' });
    await s.ask(ask);
    expect(seen[0].auth).toBeUndefined();
    await s.change({ enabled: true, baseUrl: base, model: 'm', key: 'sk-secret' });
    expect(await s.change({ enabled: true, baseUrl: base, model: 'm', key: '' })).toMatchObject({ hasKey: false });
    expect(fs.readFileSync(file, 'utf8')).not.toContain('"key"');
  });

  it('without encryption the key lives only until the app closes', async () => {
    const s = make(vault(false));
    expect(await s.change({ enabled: true, baseUrl: base, model: 'm', key: 'sk-secret' })).toMatchObject({ hasKey: true });
    await s.ask(ask);
    expect(seen[0].auth).toBe('Bearer sk-secret');
    expect(fs.readFileSync(file, 'utf8')).not.toContain('"key"');
    expect(await make(vault(false)).settings()).toMatchObject({ hasKey: false });
  });

  it('refuses addresses that would leak the key or are no server', async () => {
    const s = make();
    for (const url of ['', 'nonsense', 'file:///C:/x', 'javascript:alert(1)', 'https://user:pw@host/v1', 'https://host/v1?key=1']) {
      await expect(s.change({ enabled: true, baseUrl: url, model: 'm' })).rejects.toThrow();
    }
    await expect(s.change({ enabled: true, baseUrl: 'http://host.example/v1', model: 'm', key: 'k' })).rejects.toThrow('https');
    await expect(s.change({ enabled: true, baseUrl: base, model: ' ' })).rejects.toThrow('model');
    await expect(s.change({ enabled: true, baseUrl: base, model: 'm', key: 'a\r\nX-Evil: 1' })).rejects.toThrow('key');
    await expect(s.change(null)).rejects.toThrow();
    expect(await s.settings()).toMatchObject({ enabled: false, hasKey: false });
    expect(checkBaseUrl('http://[::1]:1234/v1')).toMatchObject({ local: true, secure: true });
    expect(checkBaseUrl('http://127.evil.example/v1')).toMatchObject({ local: false, secure: false });
    expect(assistantProblem({ baseUrl: 'http://192.168.1.5/v1', model: 'm' }, false)).toBe('');
  });

  it('says in plain words what went wrong', async () => {
    const s = make();
    await s.change({ enabled: true, baseUrl: base, model: 'm' });
    const cases: Array<[number, string, string]> = [
      [401, '{}', 'refused the key'],
      [404, '{}', 'does not know'],
      [429, '{}', 'too many requests'],
      [500, '{"error":{"message":"redirect loop inside"}}', '(500): redirect loop inside'],
      [200, '<html>', 'cannot read'],
      [200, '{"choices":[]}', 'cannot read'],
    ];
    for (const [status, body, text] of cases) {
      reply = (res) => res.writeHead(status).end(body);
      await expect(s.ask(ask)).rejects.toThrow(text);
    }
    server.closeAllConnections();
    await new Promise((r) => server.close(r));
    await expect(s.ask(ask)).rejects.toThrow('cannot be reached. Is it running?');
    server = http.createServer().listen(0); // for afterEach
  });

  it('does not follow a redirect, which could carry the text elsewhere', async () => {
    const s = make();
    await s.change({ enabled: true, baseUrl: base, model: 'm', key: 'sk-secret' });
    reply = (res) => res.writeHead(307, { Location: '/other' }).end();
    await expect(s.ask(ask)).rejects.toThrow('cannot be reached');
    expect(seen.map((r) => r.url)).toEqual(['/v1/chat/completions']);
  });

  it('stops at an endless answer, a silent server and Cancel', async () => {
    const s = make(vault(), 300);
    await s.change({ enabled: true, baseUrl: base, model: 'm' });
    reply = (res) => res.end('x'.repeat(MAX_REPLY_BYTES + 1));
    await expect(s.ask(ask)).rejects.toThrow('too long');
    reply = () => {};
    await expect(s.ask(ask)).rejects.toThrow('did not answer within');
    const slow = make();
    await slow.change({ enabled: true, baseUrl: base, model: 'm' });
    const pending = expect(slow.ask(ask)).rejects.toThrow('Cancelled');
    await new Promise((r) => setTimeout(r, 50));
    slow.cancel();
    await pending;
  });

  it('checks what the renderer sends', async () => {
    const s = make();
    await s.change({ enabled: true, baseUrl: base, model: 'm' });
    for (const bad of [null, [], [{ role: 'tool', content: 'x' }], [{ role: 'user', content: 1 }], [{ role: 'user', content: 'x'.repeat(50_000) }], Array(20).fill(ask[0])]) {
      await expect(s.ask(bad)).rejects.toThrow();
    }
    expect(seen).toEqual([]);
  });
});
