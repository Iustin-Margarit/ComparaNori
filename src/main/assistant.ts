/**
 * Phase 8.2: the main-process side of the optional AI server.
 *
 * Security:
 *  - The renderer can neither read the stored key nor send it anywhere else: a new server address
 *    drops the old key, and a key goes only over https or to this computer.
 *  - The key is stored encrypted for this Windows user (`safeStorage`); without encryption it is
 *    kept until the app closes and not written.
 *  - Redirects are refused, replies are capped and time out, and no cookies are sent.
 *  - What comes back is text. The renderer checks it as strictly as a recipe file.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  MAX_KEY_LENGTH,
  MAX_MESSAGES,
  MAX_MESSAGE_LENGTH,
  MAX_MODEL_LENGTH,
  MAX_URL_LENGTH,
  NO_ASSISTANT,
  assistantProblem,
  checkBaseUrl,
  type AssistantSettings,
  type ChatMessage,
} from '@shared/assistant/settings';
import { requireString } from '@shared/security';

export interface KeyVault {
  available(): boolean;
  encrypt(text: string): Buffer;
  decrypt(data: Buffer): string;
}

export type FetchLike = (url: string, init: RequestInit) => Promise<Response>;

export const REPLY_TIMEOUT_MS = 120_000;
export const MAX_REPLY_BYTES = 1024 * 1024;

interface Stored {
  enabled: boolean;
  baseUrl: string;
  model: string;
  /** Encrypted key, base64. */
  key?: string;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

export class AssistantService {
  private stored: Stored | null = null;
  /** A key that could not be encrypted: kept in memory only. */
  private sessionKey: string | null = null;
  private running: AbortController | null = null;

  constructor(
    private readonly file: string,
    private readonly vault: KeyVault,
    private readonly fetchFn: FetchLike,
    private readonly timeoutMs = REPLY_TIMEOUT_MS
  ) {}

  private async load(): Promise<Stored> {
    if (this.stored) return this.stored;
    let s: Stored = { enabled: false, baseUrl: '', model: '' };
    try {
      const raw: unknown = JSON.parse(await fs.readFile(this.file, 'utf8'));
      if (isObject(raw) && typeof raw.baseUrl === 'string' && typeof raw.model === 'string') {
        s = { enabled: raw.enabled === true, baseUrl: raw.baseUrl, model: raw.model, ...(typeof raw.key === 'string' ? { key: raw.key } : {}) };
      }
    } catch {
      // No settings yet, or a damaged file: the assistant is off.
    }
    return (this.stored = s);
  }

  async settings(): Promise<AssistantSettings> {
    const s = await this.load();
    return s.baseUrl === '' ? { ...NO_ASSISTANT, model: s.model } : { enabled: s.enabled, baseUrl: s.baseUrl, model: s.model, hasKey: !!s.key || this.sessionKey !== null };
  }

  async change(raw: unknown): Promise<AssistantSettings> {
    if (!isObject(raw)) throw new Error('Invalid assistant settings');
    const enabled = raw.enabled === true;
    const given = requireString(raw.baseUrl, 'baseUrl', MAX_URL_LENGTH).trim();
    const model = requireString(raw.model, 'model', MAX_MODEL_LENGTH).trim();
    const newKey = raw.key === undefined ? undefined : requireString(raw.key, 'key', MAX_KEY_LENGTH).trim();
    const before = await this.load();
    const checked = given === '' ? null : checkBaseUrl(given);
    if (enabled && !checked) throw new Error('Enter the address of the server.');

    const sameServer = checked !== null && before.baseUrl !== '' && checkBaseUrl(before.baseUrl).origin === checked.origin;
    let key = sameServer && newKey === undefined ? before.key : undefined;
    let sessionKey = sameServer && newKey === undefined ? this.sessionKey : null;
    if (newKey) {
      if (/[^\x21-\x7e]/.test(newKey)) throw new Error('The key contains a space or another character a key cannot have.');
      if (this.vault.available()) key = this.vault.encrypt(newKey).toString('base64');
      else sessionKey = newKey;
    }
    const next: Stored = { enabled, baseUrl: checked?.url ?? '', model, ...(key ? { key } : {}) };
    if (enabled) {
      const problem = assistantProblem(next, !!key || sessionKey !== null);
      if (problem) throw new Error(problem);
    }
    await fs.mkdir(path.dirname(this.file), { recursive: true });
    const tmp = `${this.file}.${process.pid}.tmp`;
    await fs.writeFile(tmp, JSON.stringify(next, null, 2), 'utf8');
    await fs.rename(tmp, this.file);
    this.stored = next;
    this.sessionKey = sessionKey;
    return this.settings();
  }

  /** Sends one conversation and gives the text of the answer. */
  async ask(rawMessages: unknown): Promise<string> {
    const s = await this.load();
    if (!s.enabled) throw new Error('The AI server is switched off in Settings.');
    const messages = checkMessages(rawMessages);
    const server = checkBaseUrl(s.baseUrl);
    let key = this.sessionKey;
    if (s.key) {
      try {
        key = this.vault.decrypt(Buffer.from(s.key, 'base64'));
      } catch {
        throw new Error('The stored key cannot be read on this computer. Enter it again in Settings.');
      }
    }
    const problem = assistantProblem(s, key !== null);
    if (problem) throw new Error(problem);

    this.running?.abort();
    const abort = new AbortController();
    this.running = abort;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      abort.abort();
    }, this.timeoutMs);
    try {
      const res = await this.fetchFn(`${server.url}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(key !== null ? { Authorization: `Bearer ${key}` } : {}) },
        // No optional fields: some of these servers refuse ones they do not know.
        body: JSON.stringify({ model: s.model, messages, stream: false }),
        redirect: 'error',
        credentials: 'omit',
        cache: 'no-store',
        signal: abort.signal,
      });
      const text = await readCapped(res);
      if (!res.ok) throw new ServerError(statusMessage(res.status, text, s.model));
      return answerOf(text);
    } catch (err) {
      if (timedOut) throw new Error(`The AI server did not answer within ${Math.round(this.timeoutMs / 1000)} seconds.`);
      if (abort.signal.aborted) throw new Error('Cancelled');
      if (err instanceof ServerError || (err instanceof Error && !isNetworkError(err))) throw err;
      throw new Error(`The AI server at ${server.origin} cannot be reached.${server.local ? ' Is it running?' : ''}`);
    } finally {
      clearTimeout(timer);
      if (this.running === abort) this.running = null;
    }
  }

  cancel(): void {
    this.running?.abort();
  }
}

class ServerError extends Error {}

const isNetworkError = (err: Error): boolean => err instanceof TypeError || /net::|fetch failed|ECONN|ENOTFOUND|redirect/i.test(err.message);

function checkMessages(raw: unknown): ChatMessage[] {
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > MAX_MESSAGES) throw new Error('Invalid conversation');
  return raw.map((m: unknown): ChatMessage => {
    if (!isObject(m) || (m.role !== 'system' && m.role !== 'user' && m.role !== 'assistant')) throw new Error('Invalid conversation');
    return { role: m.role, content: requireString(m.content, 'message', MAX_MESSAGE_LENGTH) };
  });
}

async function readCapped(res: Response): Promise<string> {
  if (!res.body) return '';
  const chunks: Uint8Array[] = [];
  let size = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_REPLY_BYTES) {
      await reader.cancel();
      throw new ServerError('The answer of the AI server is too long.');
    }
    chunks.push(value);
  }
  return Buffer.concat(chunks).toString('utf8');
}

function statusMessage(status: number, body: string, model: string): string {
  if (status === 401 || status === 403) return 'The AI server refused the key. Check it in Settings.';
  if (status === 404) return `The AI server does not know this address or the model "${model}". Check both in Settings.`;
  if (status === 429) return 'The AI server says there were too many requests, or the credit is used up. Try again later.';
  let detail = '';
  try {
    const j = JSON.parse(body) as { error?: { message?: unknown } | string };
    detail = typeof j.error === 'string' ? j.error : typeof j.error?.message === 'string' ? j.error.message : '';
  } catch {
    // not JSON: the number says enough
  }
  return `The AI server answered with an error (${status})${detail ? `: ${detail.slice(0, 200)}` : '.'}`;
}

function answerOf(text: string): string {
  try {
    const j = JSON.parse(text) as { choices?: Array<{ message?: { content?: unknown } }> };
    const content = j.choices?.[0]?.message?.content;
    if (typeof content === 'string' && content.trim() !== '') return content;
  } catch {
    // handled below
  }
  throw new ServerError('The AI server gave an answer this app cannot read. Is the address right?');
}
