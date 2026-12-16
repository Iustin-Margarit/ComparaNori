/**
 * Smoke-harness command-line options (BL-042 GPU bench, 9.2 stress run). Pure, so the rules that
 * decide whether main grants a path from argv are unit-tested (Hard Rule 10: a path the renderer
 * opens must come from a dialog, a drop, or, here, the smoke harness only).
 */
import path from 'node:path';

export interface SmokeArgs {
  /** `--gpu-bench=10000000,50000000`: sizes for the GPU frame bench, or '' when absent/invalid. */
  gpuBenchSizes: string;
  /** `--stress-file=<absolute path>`: honoured only with `--smoke-test`; '' otherwise. */
  stressFile: string;
  /** `--ram-budget-mb=N`: engine RAM budget for the stress run, '0' = keep the default. */
  stressRamBudgetMb: string;
  /** 9.3a: `--point-budget=N` overrides the viewport's point budget for a bench, '0' = keep. */
  benchPointBudget: string;
  /** 9.3: `--raster-mode=webgpu-hqs|webgpu-fast` for a bench, '' = keep. */
  benchRasterMode: string;
  /** 9.3b: `--bench-backend=webgl2` benches the WebGL 2 fallback (old PCs), '' = keep. */
  benchBackend: string;
}

export function argValue(argv: readonly string[], name: string): string {
  const prefix = `--${name}=`;
  return argv.find((a) => a.startsWith(prefix))?.slice(prefix.length) ?? '';
}

export function parseSmokeArgs(argv: readonly string[]): SmokeArgs {
  const isSmokeTest = argv.includes('--smoke-test');
  const bench = argValue(argv, 'gpu-bench');
  const stress = argValue(argv, 'stress-file');
  const budget = argValue(argv, 'ram-budget-mb');
  const points = argValue(argv, 'point-budget');
  const mode = argValue(argv, 'raster-mode');
  const backend = argValue(argv, 'bench-backend');
  return {
    gpuBenchSizes: /^[0-9,]+$/.test(bench) ? bench : '',
    stressFile: isSmokeTest && stress !== '' && path.isAbsolute(stress) ? stress : '',
    stressRamBudgetMb: /^[0-9]{1,7}$/.test(budget) ? budget : '0',
    benchPointBudget: /^[0-9]{1,9}$/.test(points) ? points : '0',
    benchRasterMode: mode === 'webgpu-hqs' || mode === 'webgpu-fast' ? mode : '',
    benchBackend: backend === 'webgl2' ? backend : '',
  };
}
