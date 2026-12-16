/** H-18: array-backed binary max-heap keyed by a numeric score (O(log n) push / pop). */
export class MaxHeap<T> {
  private readonly items: T[] = [];
  private readonly scores: number[] = [];

  get size(): number {
    return this.items.length;
  }

  push(item: T, score: number): void {
    const items = this.items;
    const scores = this.scores;
    let i = items.length;
    items.push(item);
    scores.push(score);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (scores[p] >= score) break;
      items[i] = items[p];
      scores[i] = scores[p];
      i = p;
    }
    items[i] = item;
    scores[i] = score;
  }

  /** Highest score first; undefined when empty. `out.score` receives the popped score. */
  pop(out?: { score: number }): T | undefined {
    const items = this.items;
    const scores = this.scores;
    const n = items.length;
    if (n === 0) return undefined;
    const top = items[0];
    if (out) out.score = scores[0];
    const lastItem = items.pop() as T;
    const lastScore = scores.pop() as number;
    if (n > 1) {
      const m = n - 1;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        if (l >= m) break;
        const r = l + 1;
        const c = r < m && scores[r] > scores[l] ? r : l;
        if (scores[c] <= lastScore) break;
        items[i] = items[c];
        scores[i] = scores[c];
        i = c;
      }
      items[i] = lastItem;
      scores[i] = lastScore;
    }
    return top;
  }

  clear(): void {
    this.items.length = 0;
    this.scores.length = 0;
  }
}
