import { describe, expect, it } from 'vitest';
import { gpuPreferenceSwitch, HIGH_PERFORMANCE_GPU_SWITCH } from '../src/main/gpuPreference';

describe('BL-088: main asks Chromium for the discrete GPU', () => {
  it('asks for the high-performance GPU by default', () => {
    expect(gpuPreferenceSwitch(['electron', '.'])).toBe(HIGH_PERFORMANCE_GPU_SWITCH);
    expect(HIGH_PERFORMANCE_GPU_SWITCH).toBe('force_high_performance_gpu');
  });

  it('keeps the integrated GPU when the command line asks for it', () => {
    expect(gpuPreferenceSwitch(['electron', '.', '--force_low_power_gpu'])).toBeNull();
    expect(gpuPreferenceSwitch(['electron', '.', '--prefer-integrated-gpu'])).toBeNull();
  });

  it('is not fooled by look-alike options', () => {
    expect(gpuPreferenceSwitch(['--force_low_power_gpu=0x'])).toBe(HIGH_PERFORMANCE_GPU_SWITCH);
    expect(gpuPreferenceSwitch(['--prefer-integrated-gpus'])).toBe(HIGH_PERFORMANCE_GPU_SWITCH);
  });
});
