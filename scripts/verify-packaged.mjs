#!/usr/bin/env node
// scripts/verify-packaged.mjs — Phase 11.1 + 11.2 / BL-058 packaged-build verification.
// Verifies:
//   1. Required packaged resources exist (app.asar, native addon, THIRD_PARTY_LICENSES.txt).
//   2. Electron security fuses on the packaged executable match scripts/after-pack.cjs.
//   3. Packaged cnori_native.node has zero dynamic MSVC CRT (VCRUNTIME140/MSVCP/UCRTBASE) dependencies.
//   4. Packaged executable passes --smoke-test on WebGPU (discrete), WebGPU (low-power), and WebGL 2,
//      confirming 'self' CSP inside app.asar and utilityProcess.fork locating native-host + addon.
//   5. Hostile env (ELECTRON_RUN_AS_NODE=1, NODE_OPTIONS=--inspect) is ignored by fuses.

import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);
const { FuseState, getCurrentFuseWire } = require('@electron/fuses');
const afterPack = require(path.join(ROOT, 'scripts', 'after-pack.cjs'));

const exePath = path.resolve(
  process.argv[2] ?? path.join(ROOT, 'release', 'win-unpacked', 'ComparaNori.exe')
);
const appDir = path.dirname(exePath);
const resourcesDir = path.join(appDir, 'resources');
const addonPath = path.join(resourcesDir, 'native', 'cnori_native.node');

function assert(cond, msg) {
  if (!cond) throw new Error(`[verify-packaged] FAIL: ${msg}`);
}

function findDumpbin() {
  const vswhere = path.join(
    process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)',
    'Microsoft Visual Studio',
    'Installer',
    'vswhere.exe'
  );
  if (!fs.existsSync(vswhere)) return null;
  const vsPath = execFileSync(
    vswhere,
    ['-all', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
    { encoding: 'utf8' }
  )
    .split(/\r?\n/)
    .map((s) => s.trim())
    .find(Boolean);
  if (!vsPath) return null;
  const msvcRoot = path.join(vsPath, 'VC', 'Tools', 'MSVC');
  if (!fs.existsSync(msvcRoot)) return null;
  const versions = fs.readdirSync(msvcRoot).sort().reverse();
  for (const v of versions) {
    const candidate = path.join(msvcRoot, v, 'bin', 'Hostx64', 'x64', 'dumpbin.exe');
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function checkNativeDllDeps() {
  const dumpbin = findDumpbin();
  assert(dumpbin, 'dumpbin.exe not found via vswhere');
  const out = execFileSync(dumpbin, ['/nologo', '/dependents', addonPath], { encoding: 'utf8' });
  const dlls = [...out.matchAll(/^\s+([A-Za-z0-9._-]+\.(?:dll|exe))\s*$/gim)].map((m) => m[1]);
  const forbidden = dlls.filter((d) => /^(vcruntime|msvcp|ucrtbase|concrt)/i.test(d));
  assert(forbidden.length === 0, `Packaged addon has dynamic CRT dependencies: ${forbidden.join(', ')}`);
  console.log(`[verify-packaged] dumpbin /dependents OK: ${dlls.join(', ')}`);
}

async function checkFuses() {
  const wire = await getCurrentFuseWire(exePath);
  for (const [key, expectedBool] of Object.entries(afterPack.PACKAGED_FUSES)) {
    if (key === 'version') continue;
    const expected = expectedBool ? FuseState.ENABLE : FuseState.DISABLE;
    assert(wire[key] === expected, `Fuse ${key}: expected ${expected}, got ${wire[key]}`);
  }
  console.log('[verify-packaged] Electron fuses verified OK.');
}

function runPackaged(label, args, extraEnv = {}, timeoutMs = 60_000) {
  return new Promise((resolve, reject) => {
    const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-pkg-smoke-'));
    const env = { ...process.env };
    delete env.ELECTRON_RUN_AS_NODE;
    delete env.NODE_OPTIONS;
    Object.assign(env, extraEnv);

    const child = spawn(exePath, [...args, `--user-data-dir=${userDataDir}`], {
      cwd: appDir,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => {
      stdout += d.toString('utf8');
    });
    child.stderr.on('data', (d) => {
      stderr += d.toString('utf8');
    });

    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        child.kill('SIGKILL');
      } catch {
        // already exited
      }
    }, timeoutMs);

    child.on('error', (err) => {
      clearTimeout(timer);
      fs.rmSync(userDataDir, { recursive: true, force: true });
      reject(err);
    });

    child.on('exit', (code) => {
      clearTimeout(timer);
      fs.rmSync(userDataDir, { recursive: true, force: true });
      if (timedOut) {
        reject(new Error(`[verify-packaged] ${label} timed out after ${timeoutMs}ms\n${stdout}\n${stderr}`));
        return;
      }
      const match = /\[SMOKE_RESULT\]\s*(\{.*\})/.exec(stdout);
      const report = match ? JSON.parse(match[1]) : null;
      resolve({ code, stdout, stderr, report });
    });
  });
}

function assertSmokeOk(label, res, expectedBackend, requireDeviceLoss) {
  assert(res.code === 0, `${label}: exit code ${res.code}\nSTDOUT:\n${res.stdout}\nSTDERR:\n${res.stderr}`);
  assert(res.report && res.report.ok === true, `${label}: missing or failing SMOKE_RESULT`);
  assert(res.report.nativeLoaded === true, `${label}: nativeLoaded is not true`);
  assert(res.report.gpuBackend === expectedBackend, `${label}: expected ${expectedBackend}, got ${res.report.gpuBackend}`);
  assert(res.report.security?.ok === true, `${label}: security check failed: ${JSON.stringify(res.report.security)}`);
  assert(res.report.security?.cspStrict === true, `${label}: cspStrict is not true`);
  assert(res.report.shiftReconcile?.centroidDistPx === 0, `${label}: shiftReconcile failed`);
  if (requireDeviceLoss) {
    assert(res.report.deviceLossRecovered === true, `${label}: deviceLossRecovered is not true`);
  }
  const addonLine = /addon v[\d.]+ \(([^)]+)\)/.exec(res.stdout);
  assert(addonLine && path.resolve(addonLine[1]).toLowerCase() === path.resolve(addonPath).toLowerCase(),
    `${label}: addon was not loaded from packaged resources (${addonLine?.[1] ?? 'none'})`);
  console.log(
    `[verify-packaged] ${label} OK | backend=${res.report.gpuBackend} (${res.report.gpuDescription}) | startup=${res.report.startupMs} ms | security=ok`
  );
}

async function main() {
  assert(fs.existsSync(exePath), `Packaged exe missing: ${exePath}`);
  assert(fs.existsSync(path.join(resourcesDir, 'app.asar')), 'resources/app.asar missing');
  assert(fs.existsSync(addonPath), 'resources/native/cnori_native.node missing');
  assert(fs.existsSync(path.join(resourcesDir, 'THIRD_PARTY_LICENSES.txt')), 'resources/THIRD_PARTY_LICENSES.txt missing');

  const asarMb = (fs.statSync(path.join(resourcesDir, 'app.asar')).size / (1024 * 1024)).toFixed(2);
  console.log(`[verify-packaged] Target: ${exePath} (app.asar: ${asarMb} MB)`);

  await checkFuses();
  checkNativeDllDeps();

  const rtx = await runPackaged('WebGPU (discrete)', ['--smoke-test']);
  assertSmokeOk('WebGPU (discrete)', rtx, 'webgpu', true);

  const igpu = await runPackaged('WebGPU (low-power)', ['--smoke-test', '--force_low_power_gpu']);
  assertSmokeOk('WebGPU (low-power)', igpu, 'webgpu', true);

  const gl = await runPackaged('WebGL 2 (--disable-gpu)', ['--smoke-test', '--disable-gpu']);
  assertSmokeOk('WebGL 2 (--disable-gpu)', gl, 'webgl2', false);

  const fuseHostile = await runPackaged(
    'Hostile env fuse test',
    ['-e', "console.log('RUN_AS_NODE_BREACH')", '--smoke-test', '--disable-gpu'],
    { ELECTRON_RUN_AS_NODE: '1', NODE_OPTIONS: '--inspect=9229' }
  );
  assert(
    !(fuseHostile.stdout + fuseHostile.stderr).includes('RUN_AS_NODE_BREACH'),
    'RunAsNode fuse failed: arbitrary -e script executed!'
  );
  assertSmokeOk('Hostile env fuse test', fuseHostile, 'webgl2', false);

  console.log('[verify-packaged] ALL PACKAGED CHECKS PASSED.');
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
