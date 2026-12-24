/** Phase 8.7: canvas pictures to a WebM file with the browser's own encoder (WebCodecs). */
import { WebmWriter, type WriteAt } from './webmWriter';

export interface VideoFormat {
  width: number;
  height: number;
  fps: number;
}

/** Bits per pixel and frame. Point clouds are full of fine detail; less than this turns it to mush. */
const BITS_PER_PIXEL = 0.15;
/** A player can jump to these. */
const KEY_FRAME_SECONDS = 2;
const MAX_QUEUED_FRAMES = 4;

export function videoBitrate({ width, height, fps }: VideoFormat): number {
  return Math.round(width * height * fps * BITS_PER_PIXEL);
}

/** VP9 level for a size and frame rate, as the codec string wants it (10 = level 1.0). */
export function vp9Level({ width, height, fps }: VideoFormat): number {
  const rate = width * height * fps;
  if (width * height <= 983_040 && rate <= 36_864_000) return 31;
  if (width * height <= 2_228_224 && rate <= 83_558_400) return 40;
  if (width * height <= 2_228_224 && rate <= 160_432_128) return 41;
  if (rate <= 311_951_360) return 50;
  return 51;
}

type Choice = { config: VideoEncoderConfig; id: 'V_VP9' | 'V_VP8' };

async function chooseCodec(format: VideoFormat): Promise<Choice> {
  if (typeof VideoEncoder !== 'function') throw new Error('This computer cannot encode video; export images instead');
  const base = {
    width: format.width,
    height: format.height,
    framerate: format.fps,
    bitrate: videoBitrate(format),
    latencyMode: 'quality' as const,
  };
  const choices: Choice[] = [
    { id: 'V_VP9', config: { ...base, codec: `vp09.00.${vp9Level(format)}.08` } },
    { id: 'V_VP8', config: { ...base, codec: 'vp8' } },
  ];
  for (const c of choices) {
    const ok = await VideoEncoder.isConfigSupported(c.config).then((r) => r.supported === true, () => false);
    if (ok) return c;
  }
  throw new Error('This computer cannot encode video of this size; choose a smaller one or export images');
}

export class VideoFileEncoder {
  private readonly format: VideoFormat;
  private readonly encoder: VideoEncoder;
  private writer: WebmWriter | null = null;
  private error: Error | null = null;
  /** Writes happen one after the other, in the order the frames came out. */
  private writes: Promise<void> = Promise.resolve();
  private pendingWrites = 0;
  /** Resumes `add` when the encoder has room again, or has failed. */
  private wake: () => void = () => {};

  private constructor(format: VideoFormat, frameCount: number, choice: Choice, write: WriteAt) {
    this.format = format;
    const fail = (e: unknown): void => {
      this.error ??= e instanceof Error ? e : new Error(String(e));
      this.wake();
    };
    this.encoder = new VideoEncoder({
      error: fail,
      output: (chunk, meta) => {
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        const colorSpace = meta?.decoderConfig?.colorSpace;
        this.pendingWrites += 1;
        this.writes = this.writes
          .then(() => {
            if (this.error) return;
            this.writer ??= new WebmWriter(write, { codec: choice.id, ...format, frameCount, colorSpace });
            return this.writer.addFrame(data, chunk.type === 'key');
          })
          .catch(fail)
          .finally(() => {
            this.pendingWrites -= 1;
          });
      },
    });
    this.encoder.addEventListener('dequeue', () => this.wake());
    this.encoder.configure(choice.config);
  }

  static async create(format: VideoFormat, frameCount: number, write: WriteAt): Promise<VideoFileEncoder> {
    return new VideoFileEncoder(format, frameCount, await chooseCodec(format), write);
  }

  /** Hands over frame `index`; waits while the encoder or the disk is behind. */
  async add(picture: HTMLCanvasElement | OffscreenCanvas, index: number): Promise<void> {
    const us = 1e6 / this.format.fps;
    const frame = new VideoFrame(picture, { timestamp: Math.round(index * us), duration: Math.round(us), alpha: 'discard' });
    try {
      if (this.error) throw this.error;
      this.encoder.encode(frame, { keyFrame: index % (this.format.fps * KEY_FRAME_SECONDS) === 0 });
    } finally {
      frame.close();
    }
    while (!this.error && this.encoder.encodeQueueSize > MAX_QUEUED_FRAMES) {
      await new Promise<void>((resume) => (this.wake = resume));
    }
    if (this.pendingWrites > MAX_QUEUED_FRAMES) await this.writes;
    if (this.error) throw this.error;
  }

  async finish(): Promise<void> {
    if (!this.error) await this.encoder.flush().catch((e: unknown) => (this.error ??= e instanceof Error ? e : new Error(String(e))));
    await this.writes;
    this.close();
    if (this.error) throw this.error;
    if (!this.writer) throw new Error('The video has no frames');
    await this.writer.finish();
  }

  close(): void {
    if (this.encoder.state !== 'closed') this.encoder.close();
  }
}
