import { describe, expect, it } from 'vitest';
import path from 'node:path';
import { argValue, parseSmokeArgs } from '../src/main/smokeArgs';

const abs = path.resolve('stress', 's500.las');

describe('9.2 smoke-harness arguments', () => {
  it('honours --stress-file only in a smoke run, so main never grants an argv path otherwise', () => {
    expect(parseSmokeArgs(['electron', '.', `--stress-file=${abs}`]).stressFile).toBe('');
    expect(parseSmokeArgs(['electron', '.', '--smoke-test', `--stress-file=${abs}`]).stressFile).toBe(abs);
  });

  it('rejects a relative or empty stress path', () => {
    expect(parseSmokeArgs(['--smoke-test', '--stress-file=stress/s500.las']).stressFile).toBe('');
    expect(parseSmokeArgs(['--smoke-test', '--stress-file=']).stressFile).toBe('');
    expect(parseSmokeArgs(['--smoke-test']).stressFile).toBe('');
  });

  it('accepts a numeric RAM budget and falls back to 0 (default budget) otherwise', () => {
    expect(parseSmokeArgs(['--ram-budget-mb=2048']).stressRamBudgetMb).toBe('2048');
    expect(parseSmokeArgs(['--ram-budget-mb=2g']).stressRamBudgetMb).toBe('0');
    expect(parseSmokeArgs(['--ram-budget-mb=-1']).stressRamBudgetMb).toBe('0');
    expect(parseSmokeArgs([]).stressRamBudgetMb).toBe('0');
  });

  it('9.3a: accepts a numeric point budget for a bench and 0 otherwise', () => {
    expect(parseSmokeArgs(['--point-budget=4000000']).benchPointBudget).toBe('4000000');
    expect(parseSmokeArgs(['--point-budget=4e6']).benchPointBudget).toBe('0');
    expect(parseSmokeArgs([]).benchPointBudget).toBe('0');
  });

  it('9.3: accepts only known raster modes and the WebGL 2 backend', () => {
    expect(parseSmokeArgs(['--raster-mode=webgpu-fast']).benchRasterMode).toBe('webgpu-fast');
    expect(parseSmokeArgs(['--raster-mode=webgl2']).benchRasterMode).toBe('');
    expect(parseSmokeArgs(['--bench-backend=webgl2']).benchBackend).toBe('webgl2');
    expect(parseSmokeArgs(['--bench-backend=webgpu']).benchBackend).toBe('');
  });

  it('keeps the BL-042 bench-size filter', () => {
    expect(parseSmokeArgs(['--gpu-bench=10000000,50000000']).gpuBenchSizes).toBe('10000000,50000000');
    expect(parseSmokeArgs(['--gpu-bench=1e7']).gpuBenchSizes).toBe('');
  });

  it('argValue keeps "=" inside the value and needs the exact option name', () => {
    expect(argValue(['--stress-file=C:\\a=b.las'], 'stress-file')).toBe('C:\\a=b.las');
    expect(argValue(['--stress-filex=C:\\a.las'], 'stress-file')).toBe('');
  });
});
