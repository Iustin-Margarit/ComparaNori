/**
 * Phase 8.7: puts encoded video frames into a WebM file (Matroska, https://www.webmproject.org/docs/container/).
 *
 * One video track, no sound. The file is written as it grows: a cluster (one key frame and the frames
 * after it) goes out as soon as it is complete, so the length of a video does not matter for memory.
 * Sizes and the index that players seek with are known only at the end; `finish` fills them in.
 */

/** Writes `bytes` at `position`; only `finish` goes back to a position already written. */
export type WriteAt = (position: number, bytes: Uint8Array) => Promise<void>;

export interface WebmVideoInfo {
  codec: 'V_VP9' | 'V_VP8';
  width: number;
  height: number;
  fps: number;
  frameCount: number;
  /** As the encoder reports it, so players show the same colours. */
  colorSpace?: { matrix?: string | null; transfer?: string | null; primaries?: string | null; fullRange?: boolean | null };
}

type Part = Uint8Array | readonly Part[];

function flatten(parts: Part, out: Uint8Array[] = []): Uint8Array[] {
  if (parts instanceof Uint8Array) out.push(parts);
  else for (const p of parts) flatten(p, out);
  return out;
}

function join(parts: Part): Uint8Array<ArrayBuffer> {
  const list = flatten(parts);
  const all = new Uint8Array(list.reduce((n, b) => n + b.byteLength, 0));
  let at = 0;
  for (const b of list) {
    all.set(b, at);
    at += b.byteLength;
  }
  return all;
}

/** Big-endian, `width` bytes (the shortest that fits when omitted). */
function uint(value: number, width?: number): Uint8Array {
  let w = width ?? 1;
  if (width === undefined) while (w < 8 && value >= 2 ** (8 * w)) ++w;
  const out = new Uint8Array(w);
  let v = value;
  for (let i = w - 1; i >= 0; --i) {
    out[i] = v % 256;
    v = Math.floor(v / 256);
  }
  return out;
}

/** An element's length, on 8 bytes so that it can be filled in later without moving anything. */
function size8(value: number): Uint8Array {
  const out = uint(value, 8);
  out[0] = 0x01;
  return out;
}
const UNKNOWN_SIZE = new Uint8Array([0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);

function float64(value: number): Uint8Array {
  const out = new Uint8Array(8);
  new DataView(out.buffer).setFloat64(0, value);
  return out;
}

const text = (s: string): Uint8Array => new TextEncoder().encode(s);

const el = (id: number, body: Part): Uint8Array => {
  const b = join(body);
  return join([uint(id), size8(b.byteLength), b]);
};

const ID = {
  EBML: 0x1a45dfa3, Segment: 0x18538067, SeekHead: 0x114d9b74, Seek: 0x4dbb, SeekID: 0x53ab, SeekPosition: 0x53ac,
  Info: 0x1549a966, TimestampScale: 0x2ad7b1, Duration: 0x4489, MuxingApp: 0x4d80, WritingApp: 0x5741,
  Tracks: 0x1654ae6b, TrackEntry: 0xae, TrackNumber: 0xd7, TrackUID: 0x73c5, TrackType: 0x83, FlagLacing: 0x9c,
  CodecID: 0x86, DefaultDuration: 0x23e383, Video: 0xe0, PixelWidth: 0xb0, PixelHeight: 0xba,
  Colour: 0x55b0, Matrix: 0x55b1, Range: 0x55b9, Transfer: 0x55ba, Primaries: 0x55bb,
  Cluster: 0x1f43b675, Timestamp: 0xe7, SimpleBlock: 0xa3,
  Cues: 0x1c53bb6b, CuePoint: 0xbb, CueTime: 0xb3, CueTrackPositions: 0xb7, CueTrack: 0xf7, CueClusterPosition: 0xf1,
} as const;

/** WebCodecs names to the numbers of ISO/IEC 23001-8, which WebM uses. */
const MATRIX: Record<string, number> = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6, 'bt2020-ncl': 9 };
const TRANSFER: Record<string, number> = { bt709: 1, smpte170m: 6, linear: 8, 'iec61966-2-1': 13 };
const PRIMARIES: Record<string, number> = { bt709: 1, bt470bg: 5, smpte170m: 6, bt2020: 9 };

function colour(cs: WebmVideoInfo['colorSpace']): Part {
  if (!cs) return [];
  const [m, t, p] = [MATRIX[cs.matrix ?? ''], TRANSFER[cs.transfer ?? ''], PRIMARIES[cs.primaries ?? '']];
  return el(ID.Colour, [
    m === undefined ? [] : el(ID.Matrix, uint(m)),
    typeof cs.fullRange === 'boolean' ? el(ID.Range, uint(cs.fullRange ? 2 : 1)) : [],
    t === undefined ? [] : el(ID.Transfer, uint(t)),
    p === undefined ? [] : el(ID.Primaries, uint(p)),
  ]);
}

function seekHead(at: { info: number; tracks: number; cues: number }): Uint8Array {
  const seek = (id: number, position: number): Uint8Array =>
    el(ID.Seek, [el(ID.SeekID, uint(id)), el(ID.SeekPosition, uint(position, 8))]);
  return el(ID.SeekHead, [seek(ID.Info, at.info), seek(ID.Tracks, at.tracks), seek(ID.Cues, at.cues)]);
}

export class WebmWriter {
  private readonly write: WriteAt;
  private readonly info: WebmVideoInfo;
  private position = 0;
  private segmentStart = 0;
  private seekAt = 0;
  private infoAt = 0;
  private tracksAt = 0;
  private cluster: { ms: number; startsWithKey: boolean; blocks: Uint8Array[] } | null = null;
  private readonly cues: Array<{ ms: number; position: number }> = [];
  private frames = 0;

  constructor(write: WriteAt, info: WebmVideoInfo) {
    this.write = write;
    this.info = info;
  }

  private async append(bytes: Uint8Array): Promise<void> {
    await this.write(this.position, bytes);
    this.position += bytes.byteLength;
  }

  private msOf(frame: number): number {
    return Math.round((frame * 1000) / this.info.fps);
  }

  private async writeHeader(): Promise<void> {
    const { codec, width, height, fps, frameCount, colorSpace } = this.info;
    const ebml = el(ID.EBML, [
      el(0x4286, uint(1)), // EBMLVersion
      el(0x42f7, uint(1)), // EBMLReadVersion
      el(0x42f2, uint(4)), // EBMLMaxIDLength
      el(0x42f3, uint(8)), // EBMLMaxSizeLength
      el(0x4282, text('webm')),
      el(0x4287, uint(4)), // DocTypeVersion
      el(0x4285, uint(2)), // DocTypeReadVersion
    ]);
    const segment = join([uint(ID.Segment), UNKNOWN_SIZE]);
    const seek = seekHead({ info: 0, tracks: 0, cues: 0 });
    const infoEl = el(ID.Info, [
      el(ID.TimestampScale, uint(1_000_000)),
      el(ID.Duration, float64((frameCount * 1000) / fps)),
      el(ID.MuxingApp, text('ComparaNori')),
      el(ID.WritingApp, text('ComparaNori')),
    ]);
    const tracks = el(ID.Tracks, [
      el(ID.TrackEntry, [
        el(ID.TrackNumber, uint(1)),
        el(ID.TrackUID, uint(1)),
        el(ID.TrackType, uint(1)),
        el(ID.FlagLacing, uint(0)),
        el(ID.CodecID, text(codec)),
        el(ID.DefaultDuration, uint(Math.round(1e9 / fps))),
        el(ID.Video, [el(ID.PixelWidth, uint(width)), el(ID.PixelHeight, uint(height)), colour(colorSpace)]),
      ]),
    ]);
    this.segmentStart = ebml.byteLength + segment.byteLength;
    this.seekAt = this.segmentStart;
    this.infoAt = seek.byteLength;
    this.tracksAt = this.infoAt + infoEl.byteLength;
    await this.append(join([ebml, segment, seek, infoEl, tracks]));
  }

  private async flushCluster(): Promise<void> {
    if (!this.cluster) return;
    const { ms, startsWithKey, blocks } = this.cluster;
    this.cluster = null;
    // A player that jumps starts decoding there, which only works at a key frame.
    if (startsWithKey) this.cues.push({ ms, position: this.position - this.segmentStart });
    await this.append(el(ID.Cluster, [el(ID.Timestamp, uint(ms)), blocks]));
  }

  /** Frames in order, the first one a key frame. */
  async addFrame(data: Uint8Array, isKey: boolean): Promise<void> {
    if (this.frames === 0) {
      if (!isKey) throw new Error('A video must start with a key frame');
      await this.writeHeader();
    }
    const ms = this.msOf(this.frames++);
    // A block's time is a signed 16-bit offset from its cluster.
    if (isKey || (this.cluster && ms - this.cluster.ms > 32_000)) await this.flushCluster();
    this.cluster ??= { ms, startsWithKey: isKey, blocks: [] };
    const head = new Uint8Array([0x81, 0, 0, isKey ? 0x80 : 0]);
    new DataView(head.buffer).setInt16(1, ms - this.cluster.ms);
    this.cluster.blocks.push(el(ID.SimpleBlock, [head, data]));
  }

  /** Writes what is left, the index and the sizes. Returns the size of the file. */
  async finish(): Promise<number> {
    if (this.frames !== this.info.frameCount) {
      throw new Error(`The video has ${this.frames} frames instead of ${this.info.frameCount}`);
    }
    await this.flushCluster();
    const cuesAt = this.position - this.segmentStart;
    await this.append(
      el(
        ID.Cues,
        this.cues.map((c) =>
          el(ID.CuePoint, [
            el(ID.CueTime, uint(c.ms)),
            el(ID.CueTrackPositions, [el(ID.CueTrack, uint(1)), el(ID.CueClusterPosition, uint(c.position))]),
          ])
        )
      )
    );
    await this.write(this.seekAt, seekHead({ info: this.infoAt, tracks: this.tracksAt, cues: cuesAt }));
    await this.write(this.segmentStart - 8, size8(this.position - this.segmentStart));
    return this.position;
  }
}
