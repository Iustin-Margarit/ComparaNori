/**
 * Streaming, zero-dependency single-file project container (.cnoriproj).
 *
 * Binary layout (little-endian):
 *   [8 B]  Magic: "CNPRJ01\0"
 *   [4 B]  Format version: uint32 (1)
 *   [4 B]  Entry count: uint32
 *   Repeated `entryCount` times:
 *     [4 B]  nameLen: uint32 (UTF-8 bytes, <= 200)
 *     [nameLen B] entry name (strictly validated by isSafeArchiveEntryName)
 *     [8 B]  dataLen: uint64
 *     [dataLen B] raw entry bytes (streamed in 4 MiB chunks)
 *
 * Designed for multi-GB point cloud projects without loading whole files into JS heap.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { isSafeArchiveEntryName } from '@shared/security';

const MAGIC = Buffer.from('CNPRJ01\0', 'ascii');
const FORMAT_VERSION = 1;
const MAX_ENTRIES = 4096;
/** Every cloud, mesh and polyline item is one asset (BL-121); the other entry is the manifest. */
export const MAX_PROJECT_ASSETS = MAX_ENTRIES - 1;
const MAX_MANIFEST_BYTES = 32 * 1024 * 1024;
const CHUNK_SIZE = 4 * 1024 * 1024;

export interface ArchiveWriteEntry {
  name: string;
  /** Either in-memory bytes (e.g. manifest.json) or an on-disk file path streamed in chunks. */
  data?: Uint8Array;
  filePath?: string;
}

/** The asset files a project's manifest names (an item's name or a label may look like one). */
export function assetsInManifest(manifestJson: string): Set<string> {
  const { entities } = JSON.parse(manifestJson) as { entities?: Array<{ assetEntry?: unknown } | null> };
  const named = (Array.isArray(entities) ? entities : []).map((e) => e?.assetEntry);
  return new Set(named.filter((n): n is string => typeof n === 'string'));
}

async function writeAll(fh: fs.FileHandle, buf: Uint8Array): Promise<void> {
  let off = 0;
  while (off < buf.byteLength) {
    const { bytesWritten } = await fh.write(buf, off, buf.byteLength - off);
    if (bytesWritten <= 0) throw new Error('Short write while saving project archive');
    off += bytesWritten;
  }
}

async function readExact(fh: fs.FileHandle, buf: Uint8Array, pos: number): Promise<void> {
  let off = 0;
  while (off < buf.byteLength) {
    const { bytesRead } = await fh.read(buf, off, buf.byteLength - off, pos + off);
    if (bytesRead <= 0) throw new Error('Unexpected end of project file (truncated or corrupted)');
    off += bytesRead;
  }
}

/**
 * Writes a `.cnoriproj` archive atomically (`.tmp` -> rename) so a failed/cancelled save never
 * corrupts an existing project file.
 */
export async function writeProjectArchive(
  outPath: string,
  entries: readonly ArchiveWriteEntry[],
  /** 12.1b: aborted when the app closes; the temporary file is removed and `outPath` stays as it was. */
  signal?: AbortSignal
): Promise<{ fileBytes: number }> {
  if (entries.length === 0 || entries.length > MAX_ENTRIES) {
    throw new Error(`Project archive entry count out of range: ${entries.length}`);
  }
  const seen = new Set<string>();
  for (const e of entries) {
    if (!isSafeArchiveEntryName(e.name)) {
      throw new Error(`Unsafe project entry name: ${JSON.stringify(e.name)}`);
    }
    if (seen.has(e.name)) {
      throw new Error(`Duplicate project entry: ${e.name}`);
    }
    seen.add(e.name);
    if (!e.data && !e.filePath) {
      throw new Error(`Project entry '${e.name}' has neither data nor filePath`);
    }
  }

  const tmpPath = `${outPath}.cnoritmp-${process.pid}-${Date.now()}`;
  const fh = await fs.open(tmpPath, 'w');
  const copyBuf = Buffer.allocUnsafe(CHUNK_SIZE);
  let totalBytes = 0;

  try {
    const header = Buffer.alloc(16);
    MAGIC.copy(header, 0);
    header.writeUInt32LE(FORMAT_VERSION, 8);
    header.writeUInt32LE(entries.length, 12);
    await writeAll(fh, header);
    totalBytes += 16;

    for (const entry of entries) {
      const nameBytes = Buffer.from(entry.name, 'utf8');
      const dataLen = entry.data
        ? BigInt(entry.data.byteLength)
        : BigInt((await fs.stat(entry.filePath!)).size);

      const entryHdr = Buffer.alloc(4 + nameBytes.length + 8);
      entryHdr.writeUInt32LE(nameBytes.length, 0);
      nameBytes.copy(entryHdr, 4);
      entryHdr.writeBigUInt64LE(dataLen, 4 + nameBytes.length);
      await writeAll(fh, entryHdr);
      totalBytes += entryHdr.length;

      if (entry.data) {
        await writeAll(fh, entry.data);
        totalBytes += entry.data.byteLength;
      } else {
        const src = await fs.open(entry.filePath!, 'r');
        try {
          let remaining = Number(dataLen);
          let srcPos = 0;
          while (remaining > 0) {
            signal?.throwIfAborted();
            const want = Math.min(remaining, copyBuf.length);
            const { bytesRead } = await src.read(copyBuf, 0, want, srcPos);
            if (bytesRead <= 0) throw new Error(`Unexpected EOF reading staged file for ${entry.name}`);
            await writeAll(fh, copyBuf.subarray(0, bytesRead));
            srcPos += bytesRead;
            remaining -= bytesRead;
            totalBytes += bytesRead;
          }
        } finally {
          await src.close();
        }
      }
    }

    signal?.throwIfAborted();
    // On the disk before it takes the place of the old project: a power cut must not cost both.
    await fh.sync();
    await fh.close();
    await fs.rename(tmpPath, outPath);
    return { fileBytes: totalBytes };
  } catch (err) {
    await fh.close().catch(() => {});
    await fs.unlink(tmpPath).catch(() => {});
    throw err;
  }
}

export interface ExtractedArchive {
  manifestJson: string;
  /** Map from archive entry name -> absolute path inside `extractDir`. */
  extractedPaths: Record<string, string>;
}

/**
 * Extracts a `.cnoriproj` archive into `extractDir`, strictly validating every header field and
 * byte count against file size before reading (untrusted-input safe).
 */
export async function extractProjectArchive(
  projectPath: string,
  extractDir: string
): Promise<ExtractedArchive> {
  const st = await fs.stat(projectPath);
  if (!st.isFile() || st.size < 16) {
    throw new Error('Invalid project file: file is too small');
  }
  const fileSize = BigInt(st.size);
  const fh = await fs.open(projectPath, 'r');
  const copyBuf = Buffer.allocUnsafe(CHUNK_SIZE);

  try {
    const header = Buffer.alloc(16);
    await readExact(fh, header, 0);
    if (!header.subarray(0, 8).equals(MAGIC)) {
      throw new Error('Not a valid ComparaNori project file (bad magic header)');
    }
    const version = header.readUInt32LE(8);
    if (version !== FORMAT_VERSION) {
      throw new Error(`Unsupported ComparaNori project version ${version} (expected ${FORMAT_VERSION})`);
    }
    const entryCount = header.readUInt32LE(12);
    if (entryCount === 0 || entryCount > MAX_ENTRIES) {
      throw new Error(`Invalid project entry count: ${entryCount}`);
    }

    let pos = 16n;
    let manifestJson: string | null = null;
    const extractedPaths: Record<string, string> = {};
    const seen = new Set<string>();
    const resolvedRoot = path.resolve(extractDir);

    for (let i = 0; i < entryCount; i++) {
      if (pos + 4n > fileSize) throw new Error('Truncated project entry header');
      const lenBuf = Buffer.alloc(4);
      await readExact(fh, lenBuf, Number(pos));
      pos += 4n;
      const nameLen = lenBuf.readUInt32LE(0);
      if (nameLen === 0 || nameLen > 200 || pos + BigInt(nameLen) + 8n > fileSize) {
        throw new Error('Invalid or truncated project entry name');
      }
      const nameBuf = Buffer.alloc(nameLen);
      await readExact(fh, nameBuf, Number(pos));
      pos += BigInt(nameLen);
      const name = nameBuf.toString('utf8');
      if (!isSafeArchiveEntryName(name) || seen.has(name)) {
        throw new Error(`Invalid or duplicate project entry name: ${JSON.stringify(name)}`);
      }
      seen.add(name);

      const sizeBuf = Buffer.alloc(8);
      await readExact(fh, sizeBuf, Number(pos));
      pos += 8n;
      const dataLen = sizeBuf.readBigUInt64LE(0);
      if (pos + dataLen > fileSize) {
        throw new Error(`Project entry '${name}' extends past end of file`);
      }

      if (name === 'manifest.json') {
        if (dataLen > BigInt(MAX_MANIFEST_BYTES)) {
          throw new Error('Project manifest exceeds size limit');
        }
        const mBuf = Buffer.alloc(Number(dataLen));
        await readExact(fh, mBuf, Number(pos));
        manifestJson = mBuf.toString('utf8');
      } else {
        const destPath = path.resolve(resolvedRoot, name);
        if (!destPath.startsWith(resolvedRoot + path.sep)) {
          throw new Error(`Project entry escapes staging directory: ${name}`);
        }
        await fs.mkdir(path.dirname(destPath), { recursive: true });
        const dst = await fs.open(destPath, 'w');
        try {
          let remaining = Number(dataLen);
          let curPos = Number(pos);
          while (remaining > 0) {
            const want = Math.min(remaining, copyBuf.length);
            await readExact(fh, copyBuf.subarray(0, want), curPos);
            await writeAll(dst, copyBuf.subarray(0, want));
            curPos += want;
            remaining -= want;
          }
        } finally {
          await dst.close();
        }
        extractedPaths[name] = destPath;
      }

      pos += dataLen;
    }

    if (manifestJson === null) {
      throw new Error('Project file is missing manifest.json');
    }
    return { manifestJson, extractedPaths };
  } finally {
    await fh.close();
  }
}
