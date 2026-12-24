/**
 * Phase 8.7: writes a flythrough while the renderer makes it, a piece at a time.
 *
 * A video goes to a temporary file next to the chosen one and takes its name only when it is
 * complete; pictures go to a new folder of their own. A cancel, an error or closing the app removes
 * what was written, and nothing that was there before is touched until the video is ready.
 * No Electron here, so the tests drive it directly.
 */
import crypto from 'node:crypto';
import { rmdirSync, unlinkSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { MAX_FILM_FRAMES } from '@shared/film';
import { IpcArgumentError } from '@shared/security';

interface VideoSession {
  kind: 'webm';
  target: string;
  temp: string;
  /** The save dialog asked about replacing a file of this name. */
  mayReplace: boolean;
  file: fs.FileHandle;
  size: number;
}

interface FramesSession {
  kind: 'png';
  folder: string;
  written: Set<string>;
  /** Set when it is removed, so that a picture still being written goes too. */
  aborted: boolean;
}

type Session = VideoSession | FramesSession;

const errorCode = (err: unknown): string | undefined => (err as NodeJS.ErrnoException)?.code;
const isTaken = (err: unknown): boolean => errorCode(err) === 'EEXIST';
/** Only when it is certain: a name that cannot be looked at may be someone's file. */
const isFree = (p: string): Promise<boolean> => fs.lstat(p).then(() => false, (err) => errorCode(err) === 'ENOENT');

const MAX_SAME_NAMES = 999;

/** `name.webm`, then `name (2).webm`, ... */
function numbered(filePath: string, n: number): string {
  if (n < 2) return filePath;
  const { dir, name, ext } = path.parse(filePath);
  return path.join(dir, `${name} (${n})${ext}`);
}

export const frameFileName = (index: number): string => `frame_${String(index).padStart(5, '0')}.png`;

export class FilmExportService {
  private readonly sessions = new Map<string, Session>();
  /** Counts the pages that went away (`abortAllNow`). */
  private pagesGone = 0;

  private open(s: Session): string {
    const token = crypto.randomBytes(16).toString('hex');
    this.sessions.set(token, s);
    return token;
  }

  private get(token: string): Session {
    const s = this.sessions.get(token);
    if (!s) throw new IpcArgumentError('unknown video export');
    return s;
  }

  get active(): number {
    return this.sessions.size;
  }

  /**
   * Runs `open`: ask where to save, then `beginVideo` or `beginFrames`. When the page went away
   * meanwhile nobody is left to finish the export, so what was opened is removed again. Null then,
   * and when `open` gives null.
   */
  async start(open: () => Promise<string | null>): Promise<string | null> {
    const pagesGone = this.pagesGone;
    const token = await open();
    if (token === null || pagesGone === this.pagesGone) return token;
    await this.abort(token);
    return null;
  }

  /** `target` comes from the save dialog. */
  async beginVideo(target: string, mayReplace = true): Promise<string> {
    const temp = `${target}.${crypto.randomBytes(4).toString('hex')}.part`;
    const file = await fs.open(temp, 'wx');
    return this.open({ kind: 'webm', target, temp, mayReplace, file, size: 0 });
  }

  /** Makes a new folder for the pictures inside `parent` (from the folder dialog). */
  async beginFrames(parent: string, name: string): Promise<string> {
    for (let n = 1; ; ++n) {
      const folder = path.join(parent, n < 2 ? name : `${name} (${n})`);
      try {
        await fs.mkdir(folder);
      } catch (err) {
        if (isTaken(err) && n < MAX_SAME_NAMES) continue;
        throw err;
      }
      return this.open({ kind: 'png', folder, written: new Set(), aborted: false });
    }
  }

  /** `at`: byte position in a video, or the number of a picture (from 1). */
  async write(token: string, at: number, bytes: Uint8Array): Promise<void> {
    const s = this.get(token);
    if (!Number.isSafeInteger(at) || at < 0) throw new IpcArgumentError('invalid position');
    if (s.kind === 'webm') {
      if (at > s.size) throw new IpcArgumentError('a video is written without gaps');
      let done = 0;
      while (done < bytes.byteLength) {
        done += (await s.file.write(bytes, done, bytes.byteLength - done, at + done)).bytesWritten;
      }
      s.size = Math.max(s.size, at + bytes.byteLength);
      return;
    }
    if (at < 1 || at > MAX_FILM_FRAMES) throw new IpcArgumentError('invalid picture number');
    const name = frameFileName(at);
    s.written.add(name);
    try {
      await fs.writeFile(path.join(s.folder, name), bytes);
    } finally {
      if (s.aborted) {
        await fs.rm(path.join(s.folder, name), { force: true }).catch(() => {});
        await fs.rmdir(s.folder).catch(() => {});
      }
    }
  }

  /** Finishes the export and returns the video file or the folder of pictures. */
  async commit(token: string): Promise<string> {
    const s = this.get(token);
    if (s.kind === 'png') {
      this.sessions.delete(token);
      return s.folder;
    }
    await s.file.sync();
    await s.file.close();
    // An old video of this name may be open in a player. The new one is then kept under another
    // name: it may have taken an hour to make.
    let final = s.target;
    const replaced = s.mayReplace && (await fs.rename(s.temp, final).then(() => true, () => false));
    if (!replaced) {
      for (let n = 2; !(await isFree(final)); ++n) {
        if (n > MAX_SAME_NAMES) throw new Error('too many videos of this name in the folder');
        final = numbered(s.target, n);
      }
      await fs.rename(s.temp, final);
    }
    this.sessions.delete(token);
    return final;
  }

  /** Removes everything this export wrote. */
  async abort(token: string): Promise<void> {
    const s = this.sessions.get(token);
    if (!s) return;
    this.sessions.delete(token);
    if (s.kind === 'webm') {
      await s.file.close().catch(() => {});
      await fs.rm(s.temp, { force: true }).catch(() => {});
      return;
    }
    s.aborted = true;
    for (const name of s.written) await fs.rm(path.join(s.folder, name), { force: true }).catch(() => {});
    await fs.rmdir(s.folder).catch(() => {}); // stays if someone put a file of their own in it
  }

  /** The window or the app is closing: no time for promises. */
  abortAllNow(): void {
    ++this.pagesGone;
    const quietly = (fn: () => void): void => {
      try {
        fn();
      } catch {
        // Already gone, or in use; nothing else can be done while closing.
      }
    };
    for (const s of this.sessions.values()) {
      if (s.kind === 'webm') {
        void s.file.close().catch(() => {}); // Windows lets an open file be deleted
        quietly(() => unlinkSync(s.temp));
      } else {
        s.aborted = true;
        for (const name of s.written) quietly(() => unlinkSync(path.join(s.folder, name)));
        quietly(() => rmdirSync(s.folder));
      }
    }
    this.sessions.clear();
  }
}
