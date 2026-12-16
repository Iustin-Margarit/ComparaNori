/**
 * BL-088: which GPU Chromium gives the app on a hybrid (integrated + discrete) machine.
 *
 * `requestAdapter({ powerPreference: 'high-performance' })` in the renderer is only a hint:
 * on the dev laptop (Radeon 660M + RTX 3050) Chromium handed the app the integrated GPU, where
 * close views of 50M points take 34–45 ms instead of ~12 ms. The choice is made by the GPU
 * process from its command line, so main asks for the discrete GPU before the app is ready.
 * On a machine with one GPU the switch changes nothing.
 *
 * `--force_low_power_gpu` (Chromium's own switch) or `--prefer-integrated-gpu` on the command
 * line keep the integrated GPU, e.g. to save battery or to bench it.
 */
export const HIGH_PERFORMANCE_GPU_SWITCH = 'force_high_performance_gpu';

export function gpuPreferenceSwitch(argv: readonly string[]): string | null {
  const wantsIntegrated = argv.some((a) => a === '--force_low_power_gpu' || a === '--prefer-integrated-gpu');
  return wantsIntegrated ? null : HIGH_PERFORMANCE_GPU_SWITCH;
}
