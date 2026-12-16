/**
 * H-19: one VRAM budget shared by every cloud's tile streamer (no per-cloud equal split).
 *
 * Streamers reserve bytes before each upload. When the budget is full, tiles are evicted across
 * ALL streamers: first tiles not drawn in the current frame, least recently used first; then
 * (H-18) tiles drawn this frame whose LOD priority is lower than the incoming tile's. Root tiles
 * are never evicted (instant coarse coverage). If no room can be made, the upload is refused, so
 * resident bytes never exceed the budget.
 */
export interface EvictableTile {
  nodeId: number;
  byteSize: number;
  lastUsedFrame: number;
  /** LOD priority at the tile's last selection (projected point spacing in px; higher = more needed). */
  lastScore: number;
}

export interface VramBudgetClient {
  /** Tiles this client may give up (never its root). */
  evictableTiles(): Iterable<EvictableTile>;
  /** Frees one tile's GPU memory; returns its byte size (0 if it was not resident). */
  evictTile(nodeId: number): number;
}

export const MIN_VRAM_BUDGET_BYTES = 32 * 1024 * 1024;

export class SharedVramBudget {
  private limit: number;
  private used = 0;
  private readonly clients = new Set<VramBudgetClient>();
  /** Global frame number: tiles not used in this frame are "not visible". */
  frame = 0;
  evictions = 0;

  constructor(limitBytes: number) {
    this.limit = Math.max(limitBytes, MIN_VRAM_BUDGET_BYTES);
  }

  get limitBytes(): number {
    return this.limit;
  }

  get usedBytes(): number {
    return this.used;
  }

  register(c: VramBudgetClient): void {
    this.clients.add(c);
  }

  unregister(c: VramBudgetClient): void {
    this.clients.delete(c);
  }

  beginFrame(): number {
    this.frame += 1;
    return this.frame;
  }

  setLimit(bytes: number): void {
    this.limit = Math.max(bytes, MIN_VRAM_BUDGET_BYTES);
    this.makeRoom(0, Number.POSITIVE_INFINITY);
  }

  /**
   * Makes room for `bytes` and accounts them on success. `score` is the incoming tile's priority:
   * visible tiles with a lower score may be evicted for it.
   */
  reserve(bytes: number, score: number): boolean {
    if (bytes > this.limit) return false;
    if (!this.makeRoom(bytes, score)) return false;
    this.used += bytes;
    return true;
  }

  release(bytes: number): void {
    this.used = Math.max(0, this.used - bytes);
  }

  private makeRoom(bytes: number, score: number): boolean {
    if (this.used + bytes <= this.limit) return true;
    const stale: Array<{ c: VramBudgetClient; t: EvictableTile }> = [];
    const visible: Array<{ c: VramBudgetClient; t: EvictableTile }> = [];
    for (const c of this.clients) {
      for (const t of c.evictableTiles()) {
        if (t.lastUsedFrame < this.frame) stale.push({ c, t });
        else if (t.lastScore < score) visible.push({ c, t });
      }
    }
    stale.sort((a, b) => a.t.lastUsedFrame - b.t.lastUsedFrame);
    visible.sort((a, b) => a.t.lastScore - b.t.lastScore);
    for (const list of [stale, visible]) {
      for (const { c, t } of list) {
        if (this.used + bytes <= this.limit) return true;
        const freed = c.evictTile(t.nodeId);
        if (freed > 0) {
          this.used = Math.max(0, this.used - freed);
          this.evictions += 1;
        }
      }
    }
    return this.used + bytes <= this.limit;
  }
}
