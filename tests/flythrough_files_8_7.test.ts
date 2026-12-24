/** Phase 8.7: the WebM container and the files of a flythrough. */
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { WebmWriter } from '@engine/film/webmWriter';
import { videoBitrate, vp9Level } from '@engine/film/videoFrameEncoder';
import { FilmExportService } from '../src/main/filmExport';

interface El {
  id: number;
  at: number;
  body: Uint8Array;
  bodyAt: number;
}
const MASTERS = new Set([0x18538067, 0x114d9b74, 0x4dbb, 0x1549a966, 0x1654ae6b, 0xae, 0xe0, 0x1f43b675, 0x1c53bb6b, 0xbb, 0xb7]);
/** Every element of the file, in order; written from the EBML definition, not from the writer. */
function parse(buf: Uint8Array, base = 0, out: El[] = []): El[] {
  let i = 0;
  while (i < buf.length) {
    const at = i;
    const idLen = Math.clz32(buf[i]) - 23;
    let id = 0;
    for (let k = 0; k < idLen; ++k) id = id * 256 + buf[i++];
    const szLen = Math.clz32(buf[i]) - 23;
    let size = buf[i++] & (0xff >> szLen);
    for (let k = 1; k < szLen; ++k) size = size * 256 + buf[i++];
    if (i + size > buf.length) throw new Error(`element ${id.toString(16)} runs past its parent`);
    const body = buf.subarray(i, i + size);
    out.push({ id, at: base + at, body, bodyAt: base + i });
    if (MASTERS.has(id)) parse(body, base + i, out);
    i += size;
  }
  return out;
}
const num = (b: Uint8Array): number => b.reduce((n, x) => n * 256 + x, 0);

/** Writes a video of `count` fake frames and returns the file. */
async function make(count: number, fps: number, keyEvery: number): Promise<{ file: Uint8Array; writes: Array<[number, number]> }> {
  let file = new Uint8Array(0);
  const writes: Array<[number, number]> = [];
  const w = new WebmWriter(
    async (at, bytes) => {
      expect(at).toBeLessThanOrEqual(file.length);
      writes.push([at, bytes.length]);
      const next = new Uint8Array(Math.max(file.length, at + bytes.length));
      next.set(file);
      next.set(bytes, at);
      file = next;
    },
    { codec: 'V_VP9', width: 1920, height: 1080, fps, frameCount: count, colorSpace: { matrix: 'bt709', fullRange: false } }
  );
  for (let i = 0; i < count; ++i) await w.addFrame(new Uint8Array([i % 256, 7, 7]), i % keyEvery === 0);
  expect(await w.finish()).toBe(file.length);
  return { file, writes };
}

describe('8.7 WebM file', () => {
  it('holds every frame at its time, its size and its length', async () => {
    const { file } = await make(100, 30, 60);
    const els = parse(file);
    const one = (id: number): Uint8Array => els.find((e) => e.id === id)!.body;
    expect(num(one(0xb0))).toBe(1920);
    expect(num(one(0xba))).toBe(1080);
    expect(new TextDecoder().decode(one(0x86))).toBe('V_VP9');
    const d = one(0x4489);
    expect(new DataView(d.buffer, d.byteOffset, 8).getFloat64(0)).toBeCloseTo(100000 / 30, 6);
    let clusterMs = 0;
    const frames: Array<{ ms: number; key: boolean; first: number }> = [];
    for (const e of els) {
      if (e.id === 0xe7) clusterMs = num(e.body);
      if (e.id !== 0xa3) continue;
      const dv = new DataView(e.body.buffer, e.body.byteOffset, e.body.length);
      frames.push({ ms: clusterMs + dv.getInt16(1), key: (e.body[3] & 0x80) !== 0, first: e.body[4] });
    }
    expect(frames.map((f) => f.first)).toEqual(Array.from({ length: 100 }, (_, i) => i));
    expect(frames.map((f) => f.ms)).toEqual(Array.from({ length: 100 }, (_, i) => Math.round((i * 1000) / 30)));
    expect(frames.flatMap((f, i) => (f.key ? [i] : []))).toEqual([0, 60]);
  });

  it('has an index that points at the real places, so players can jump', async () => {
    const { file } = await make(150, 30, 60);
    const els = parse(file);
    const segment = els.find((e) => e.id === 0x18538067)!;
    expect(segment.bodyAt + segment.body.length).toBe(file.length);
    const clusters = els.filter((e) => e.id === 0x1f43b675).map((e) => e.at - segment.bodyAt);
    expect(els.filter((e) => e.id === 0xf1).map((e) => num(e.body))).toEqual(clusters);
    const targets = els.filter((e) => e.id === 0x53ab).map((e) => num(e.body));
    const places = els.filter((e) => e.id === 0x53ac).map((e) => num(e.body));
    targets.forEach((id, i) => expect(els.find((e) => e.id === id)!.at - segment.bodyAt).toBe(places[i]));
    expect(targets).toHaveLength(3);
  });

  it('writes as it goes: memory does not grow with the length', async () => {
    const { writes } = await make(600, 60, 120);
    expect(writes.length).toBeGreaterThanOrEqual(5 + 2);
    expect(Math.max(...writes.map(([, n]) => n))).toBeLessThan(4000);
  });

  it('never lets a frame time overflow when key frames are rare', async () => {
    const { file } = await make(1200, 30, 100_000);
    const els = parse(file);
    for (const e of els) {
      if (e.id === 0xa3) expect(new DataView(e.body.buffer, e.body.byteOffset, 4).getInt16(1)).toBeGreaterThanOrEqual(0);
    }
    // The second cluster does not start with a key frame, so a player must not jump to it.
    expect(els.filter((e) => e.id === 0x1f43b675)).toHaveLength(2);
    expect(els.filter((e) => e.id === 0xb3).map((e) => num(e.body))).toEqual([0]);
  });

  it('refuses an incomplete video', async () => {
    const w = new WebmWriter(async () => {}, { codec: 'V_VP8', width: 2, height: 2, fps: 30, frameCount: 2 });
    await expect(w.addFrame(new Uint8Array(1), false)).rejects.toThrow('key frame');
    const w2 = new WebmWriter(async () => {}, { codec: 'V_VP8', width: 2, height: 2, fps: 30, frameCount: 2 });
    await w2.addFrame(new Uint8Array(1), true);
    await expect(w2.finish()).rejects.toThrow('1 frames instead of 2');
  });

  it('asks for a VP9 level that allows the size and rate', () => {
    expect(vp9Level({ width: 1280, height: 720, fps: 30 })).toBe(31);
    expect(vp9Level({ width: 1280, height: 720, fps: 60 })).toBe(40);
    expect(vp9Level({ width: 1920, height: 1080, fps: 30 })).toBe(40);
    expect(vp9Level({ width: 1920, height: 1080, fps: 60 })).toBe(41);
    expect(vp9Level({ width: 3840, height: 2160, fps: 30 })).toBe(50);
    expect(vp9Level({ width: 3840, height: 2160, fps: 60 })).toBe(51);
    expect(videoBitrate({ width: 1920, height: 1080, fps: 30 })).toBeGreaterThan(5e6);
  });
});

describe('8.7 flythrough files', () => {
  let dir: string;
  let films: FilmExportService;
  const ls = (): string[] => fs.readdirSync(dir).sort();
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-film-'));
    films = new FilmExportService();
  });
  afterEach(() => {
    films.abortAllNow();
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  });
  const bytes = (...b: number[]): Uint8Array => new Uint8Array(b);

  it('gives the video its name only when it is complete, and may go back to fill in sizes', async () => {
    const target = path.join(dir, 'zbor șantier.webm');
    fs.writeFileSync(target, 'old');
    const t = await films.beginVideo(target);
    await films.write(t, 0, bytes(1, 2, 3));
    await films.write(t, 3, bytes(4, 5));
    await films.write(t, 1, bytes(9));
    expect(fs.readFileSync(target, 'utf8')).toBe('old');
    await expect(films.write(t, 7, bytes(1))).rejects.toThrow('without gaps');
    expect(await films.commit(t)).toBe(target);
    expect([...fs.readFileSync(target)]).toEqual([1, 9, 3, 4, 5]);
    expect(ls()).toHaveLength(1);
    expect(films.active).toBe(0);
    await expect(films.write(t, 0, bytes(1))).rejects.toThrow('unknown');
  });

  it('a cancelled video leaves the old file and nothing else', async () => {
    const target = path.join(dir, 'a.webm');
    fs.writeFileSync(target, 'old');
    const t = await films.beginVideo(target);
    await films.write(t, 0, bytes(1));
    await films.abort(t);
    await films.abort(t);
    expect(ls()).toEqual(['a.webm']);
    expect(fs.readFileSync(target, 'utf8')).toBe('old');
  });

  it('keeps the new video under another name when the old one cannot be replaced', async () => {
    const target = path.join(dir, 'a.webm');
    fs.mkdirSync(target); // a rename over it fails, as over a file open in a player
    const t = await films.beginVideo(target);
    await films.write(t, 0, bytes(1));
    expect(await films.commit(t)).toBe(path.join(dir, 'a (2).webm'));
    // A name the save dialog never asked about is not replaced either.
    fs.writeFileSync(path.join(dir, 'b.webm'), 'mine');
    const u = await films.beginVideo(path.join(dir, 'b.webm'), false);
    expect(await films.commit(u)).toBe(path.join(dir, 'b (2).webm'));
    expect(fs.readFileSync(path.join(dir, 'b.webm'), 'utf8')).toBe('mine');
  });

  it('never replaces a file nobody was asked about, even when every name is taken', async () => {
    const names = Array.from({ length: 999 }, (_, i) => (i === 0 ? 'a.webm' : `a (${i + 1}).webm`));
    for (const n of names) fs.writeFileSync(path.join(dir, n), 'mine');
    const t = await films.beginVideo(path.join(dir, 'a.webm'), false);
    await films.write(t, 0, bytes(1));
    await expect(films.commit(t)).rejects.toThrow('too many videos');
    await films.abort(t);
    expect(ls()).toEqual([...names].sort());
    for (const n of names) expect(fs.readFileSync(path.join(dir, n), 'utf8')).toBe('mine');
  });

  it('a name it cannot look at counts as taken', async () => {
    const u = await films.beginVideo(path.join(dir, 'b.webm'), false);
    const denied = (p: unknown): Promise<never> | null =>
      String(p).endsWith('b.webm') ? Promise.reject(Object.assign(new Error('EPERM'), { code: 'EPERM' })) : null;
    const { access, lstat } = fsp;
    const spies = [
      vi.spyOn(fsp, 'access').mockImplementation((p, m) => denied(p) ?? access(p, m)),
      vi.spyOn(fsp, 'lstat').mockImplementation(((p: string) => denied(p) ?? lstat(p)) as typeof fsp.lstat),
    ];
    try {
      expect(await films.commit(u)).toBe(path.join(dir, 'b (2).webm'));
    } finally {
      spies.forEach((s) => s.mockRestore());
    }
  });

  it('puts pictures in a new folder, in an order every program sorts right', async () => {
    fs.mkdirSync(path.join(dir, 'scan'));
    const t = await films.beginFrames(dir, 'scan');
    await films.write(t, 2, bytes(2));
    await films.write(t, 10, bytes(10));
    for (const bad of [0, -1, 1.5, 36_001, NaN]) await expect(films.write(t, bad, bytes(1))).rejects.toThrow('invalid');
    const folder = await films.commit(t);
    expect(folder).toBe(path.join(dir, 'scan (2)'));
    expect(fs.readdirSync(folder)).toEqual(['frame_00002.png', 'frame_00010.png']);
  });

  it('cancelled pictures go away, but not a file someone else put there', async () => {
    const t = await films.beginFrames(dir, 'a');
    await films.write(t, 1, bytes(1));
    await films.abort(t);
    expect(ls()).toEqual([]);
    const u = await films.beginFrames(dir, 'b');
    await films.write(u, 1, bytes(1));
    fs.writeFileSync(path.join(dir, 'b', 'mine.txt'), 'x');
    await films.abort(u);
    expect(fs.readdirSync(path.join(dir, 'b'))).toEqual(['mine.txt']);
  });

  it('closing the app removes everything unfinished', async () => {
    const t = await films.beginVideo(path.join(dir, 'a.webm'));
    await films.write(t, 0, bytes(1));
    const u = await films.beginFrames(dir, 'pics');
    await films.write(u, 1, bytes(1));
    films.abortAllNow();
    expect(films.active).toBe(0);
    await new Promise((r) => setTimeout(r, 100));
    expect(ls()).toEqual([]);
  });

  it('a picture still being written when the page goes away is removed too', async () => {
    const t = await films.beginFrames(dir, 'pics');
    await films.write(t, 1, bytes(1));
    const { writeFile } = fsp;
    let go = (): void => {};
    const gate = new Promise<void>((r) => (go = r));
    // The file appears just after the clean-up looked for it.
    const spy = vi.spyOn(fsp, 'writeFile').mockImplementation(async (p, data) => {
      await gate;
      fs.mkdirSync(path.dirname(String(p)), { recursive: true });
      await writeFile(p, data);
    });
    try {
      const writing = films.write(t, 2, bytes(2));
      films.abortAllNow();
      go();
      await writing.catch(() => {});
    } finally {
      spy.mockRestore();
    }
    expect(ls()).toEqual([]);
  });

  it('a page that goes away while the save window is open leaves nothing behind', async () => {
    for (const open of [() => films.beginVideo(path.join(dir, 'a.webm')), () => films.beginFrames(dir, 'pics')]) {
      let choose = (): void => {};
      const chosen = new Promise<void>((r) => (choose = r));
      const token = films.start(async () => (await chosen, open()));
      films.abortAllNow(); // the page reloads
      choose();
      expect(await token).toBeNull();
      expect(films.active).toBe(0);
      expect(ls()).toEqual([]);
    }
    expect(await films.start(async () => null)).toBeNull();
    const t = await films.start(() => films.beginVideo(path.join(dir, 'a.webm')));
    await films.write(t!, 0, bytes(1));
    expect(await films.commit(t!)).toBe(path.join(dir, 'a.webm'));
  });

  it('says so when the folder cannot be written', async () => {
    await expect(films.beginVideo(path.join(dir, 'missing', 'a.webm'))).rejects.toThrow('ENOENT');
    expect(films.active).toBe(0);
  });
});
