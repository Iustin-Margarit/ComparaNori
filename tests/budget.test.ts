import { describe, expect, it } from 'vitest';
import { computeAdaptiveHardwareBudget } from '@shared/ipc';

const GiB = 1024 * 1024 * 1024;
const MiB = 1024 * 1024;

describe('computeAdaptiveHardwareBudget', () => {
  it('selects low-spec conservative profile for old 4 GB PC with WebGL 2 fallback', () => {
    const budget = computeAdaptiveHardwareBudget(4 * GiB, 'webgl2', 256 * MiB);
    expect(budget.tier).toBe('low-spec');
    expect(budget.maxVramBudgetBytes).toBeLessThanOrEqual(512 * MiB);
    expect(budget.maxRamCacheBytes).toBeLessThanOrEqual(2 * GiB);
    expect(budget.targetPointBudget).toBe(2_500_000);
  });

  it('selects standard profile for 16 GB laptop with 4 GB VRAM WebGPU adapter', () => {
    const budget = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 1 * GiB);
    expect(budget.tier).toBe('standard');
    expect(budget.maxVramBudgetBytes).toBe(2_400 * MiB);
    expect(budget.targetPointBudget).toBe(12_000_000);
  });

  it('selects high-performance profile for workstation GPU with 32+ GB RAM', () => {
    const budget = computeAdaptiveHardwareBudget(32 * GiB, 'webgpu', 4 * GiB);
    expect(budget.tier).toBe('high-performance');
    expect(budget.maxVramBudgetBytes).toBe(4 * GiB);
    expect(budget.targetPointBudget).toBe(25_000_000);
  });
});
