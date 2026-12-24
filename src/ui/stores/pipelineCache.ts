/**
 * Phase 8.1: results of pipeline steps kept for the next run, so changing one setting reruns only the
 * steps after it. They are native clouds, held through `nativeResources` like any other: a result
 * dropped here is released by the sweep, and all are forgotten when the engine restarts.
 */
import type { StepCache, StepResult } from '@shared/pipeline/runner';
import type { NativeHolder } from './historyStore';
import { nativeHoldersChanged, registerNativeHolderSource, type NativeHolderSource } from './nativeResources';

interface Entry {
  holderId: string;
  result: StepResult;
}

const cloudsOf = (r: StepResult): number[] => [...(r.cloud ? [r.cloud.summary.id] : []), ...r.extras.map((e) => e.summary.id)];
const bytesOf = (r: StepResult): number =>
  (r.cloud?.summary.memoryBytes ?? 0) + r.extras.reduce((sum, e) => sum + e.summary.memoryBytes, 0);

let nextHolderSeq = 1;

export class PipelineCache implements StepCache, NativeHolderSource {
  /** Oldest use first. */
  private entries = new Map<string, Entry>();
  /** The engine was lost during a run, but its notice has not arrived: the ids may name other clouds. */
  private suspended = false;

  /** Counts lost engines. */
  generation = 0;

  constructor(
    private budgetBytes = Number.POSITIVE_INFINITY,
    private onChange: () => void = () => {}
  ) {}

  /** Starts keeping what the cache holds alive. Returns the undo of it. */
  register(): () => void {
    return registerNativeHolderSource(this);
  }

  get size(): number {
    return this.entries.size;
  }

  setBudget(bytes: number): void {
    this.budgetBytes = bytes;
  }

  /** The result with this key, without counting it as used. */
  peek(key: string): StepResult | undefined {
    return this.suspended ? undefined : this.entries.get(key)?.result;
  }

  get(key: string): StepResult | undefined {
    const entry = this.suspended ? undefined : this.entries.get(key);
    if (!entry) return undefined;
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.result;
  }

  set(key: string, result: StepResult): void {
    if (this.suspended) return;
    this.entries.delete(key);
    this.entries.set(key, { holderId: `pipe-result-${nextHolderSeq++}`, result });
    this.changed();
  }

  trim(inUse: ReadonlySet<number>): void {
    if (this.suspended) return;
    let total = 0;
    for (const { result } of this.entries.values()) total += bytesOf(result);
    let dropped = false;
    for (const [key, { result }] of this.entries) {
      if (total <= this.budgetBytes) break;
      if (cloudsOf(result).some((id) => inUse.has(id))) continue;
      this.entries.delete(key);
      total -= bytesOf(result);
      dropped = true;
    }
    if (dropped) this.changed();
  }

  clear(): void {
    if (this.suspended || this.entries.size === 0) return;
    this.entries.clear();
    this.changed();
  }

  /** Drops the results that do not come from the input with key `inputKey`. */
  keepOnly(inputKey: string): void {
    if (this.suspended) return;
    let dropped = false;
    for (const key of this.entries.keys()) {
      if (key !== inputKey && !key.startsWith(`${inputKey}|`)) dropped = this.entries.delete(key) || dropped;
    }
    if (dropped) this.changed();
  }

  private changed(): void {
    nativeHoldersChanged();
    this.onChange();
  }

  /**
   * A run that began at `generation` found the engine gone. Until the notice arrives nothing is used,
   * kept or released: the ids are not ours any more.
   */
  suspendSince(generation: number): void {
    if (this.generation === generation) this.suspended = true;
  }

  *holders(): Iterable<NativeHolder> {
    for (const { holderId, result } of this.entries.values()) {
      for (const cloudId of cloudsOf(result)) yield { id: holderId, cloudId, octreeMeta: null, meshId: null };
    }
  }

  engineLost(): void {
    this.entries.clear();
    this.suspended = false;
    this.generation++;
    this.onChange();
  }
}
