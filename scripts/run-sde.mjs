#!/usr/bin/env node
// H-25: run every Catch2 test under Intel SDE on CPU models WITHOUT AVX2, to prove that no
// AVX / AVX2 / FMA / BMI instruction runs outside the CPUID-dispatched kernels (AGENTS §1 ISA
// rule, §2a.7). SDE gives the program the emulated model's CPUID and stops with an error on any
// instruction that model lacks.
//
// Default models:
//   p4p  Pentium 4 Prescott (SSE3)          closest to our SSE2 baseline
//   nhm  Nehalem (SSE4.2, no AVX)            every dispatcher must take the scalar path
//   snb  Sandy Bridge (AVX, no AVX2/FMA/BMI) AVX present; the AVX2 TUs must still not run
// SDE emulates Intel models only (no AMD Zen), see `sde -help`.
//
// One SDE process per (model, test case), run in parallel: a single serial run of the whole
// suite under emulation takes far too long.
//
// SDE is not bundled (Intel Simplified Software License, free): download "Intel Software
// Development Emulator" for Windows from intel.com, unpack it, and pass its folder.
//
// Usage: node scripts/run-sde.mjs --sde <folder> [--cpus p4p,nhm,snb] [--jobs 6] [--filter "[h24]"]
//        (or set CNORI_SDE; npm run test:sde -- --sde <folder>)

import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const sdeDir = arg('sde', process.env.CNORI_SDE);
const cpus = arg('cpus', 'p4p,nhm,snb').split(',').map((c) => c.trim().replace(/^-/, '')).filter(Boolean);
const config = arg('config', 'Release');
const jobs = Math.max(1, Number(arg('jobs', String(Math.max(1, Math.min(6, os.cpus().length - 2))))));
const filter = arg('filter', '');
const timeoutMin = Number(arg('timeout-min', '60'));

if (!sdeDir) {
  console.error('Intel SDE not configured: pass --sde <folder> or set CNORI_SDE.');
  process.exit(2);
}
const sdeExe = ['sde64.exe', 'sde.exe', 'sde64', 'sde'].map((n) => path.join(sdeDir, n)).find((p) => fs.existsSync(p));
if (!sdeExe) {
  console.error(`sde64.exe / sde.exe not found in ${sdeDir}`);
  process.exit(2);
}
// --exe: run a snapshot copy (e.g. while the build folder is being rebuilt); test data paths are
// compiled in, so the copy works from any folder.
const exeArg = arg('exe', '');
const testsExe = exeArg
  ? path.resolve(exeArg)
  : path.join(ROOT, 'native', 'build', config, process.platform === 'win32' ? 'cnori_tests.exe' : 'cnori_tests');
const buildDir = path.dirname(testsExe);
if (!fs.existsSync(testsExe)) {
  console.error(`Build the tests first (${testsExe} not found): npm run test:cpp`);
  process.exit(2);
}

/** Catch2 test-spec escaping: a test name is matched literally. */
export function catchSpec(name) {
  return name.replace(/([\\,[\]*"~])/g, '\\$1');
}

const listArgs = ['--list-tests', '--verbosity', 'quiet'];
if (filter) listArgs.push(filter);
const names = execFileSync(testsExe, listArgs, { cwd: buildDir, encoding: 'utf8' })
  .split(/\r?\n/)
  .map((l) => l.trim())
  .filter(Boolean);
if (names.length === 0) {
  console.error('No test cases matched.');
  process.exit(2);
}

const queue = [];
for (const cpu of cpus) for (const name of names) queue.push({ cpu, name });
console.log(`[sde] ${names.length} test cases x ${cpus.length} models (${cpus.join(', ')}), ${jobs} at a time`);

const results = [];
const t0 = Date.now();

function runOne({ cpu, name }) {
  return new Promise((resolve) => {
    const start = Date.now();
    // Each process gets its own temp folder: test fixtures are named per process (cnori-fuzz-1, ...),
    // so two tests running side by side would otherwise share and delete each other's files.
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), `cnori-sde-${cpu}-`));
    const env = { ...process.env, TEMP: tmp, TMP: tmp, TMPDIR: tmp };
    const child = spawn(sdeExe, [`-${cpu}`, '--', testsExe, catchSpec(name)], { cwd: buildDir, env, windowsHide: true });
    let out = '';
    const keep = (d) => {
      out += d.toString();
      if (out.length > 200_000) out = out.slice(-100_000);
    };
    child.stdout.on('data', keep);
    child.stderr.on('data', keep);
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      child.kill();
    }, timeoutMin * 60_000);
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      fs.rmSync(tmp, { recursive: true, force: true });
      // Exactly one test case must have run: "(N assertions in 1 test case)" or "test cases: 1 |".
      const ranOne = /in 1 test case\b|test cases:\s+1\b/.test(out);
      // An SDE abort (illegal instruction, also during teardown after the summary) or a timeout is
      // a failure whatever was printed before it.
      const aborted = timedOut || signal !== null || /SDE ERROR|Illegal instruction/i.test(out);
      // A test that SKIPs (an AVX2-only parity test on an emulated pre-AVX2 CPU) makes Catch2 v3
      // exit with 4 ("all tests skipped"); that is the expected outcome there, not a failure.
      const skipped = !aborted && code === 4 && /test cases:\s+1\s+\|\s+1 skipped/.test(out);
      const ok = !aborted && ((code === 0 && ranOne) || skipped);
      const secs = (Date.now() - start) / 1000;
      results.push({ cpu, name, ok, skipped, code, signal, secs, out });
      const done = results.length;
      console.log(`${skipped ? 'skip' : ok ? 'ok  ' : 'FAIL'} [${done}/${queue.length}] -${cpu} ${secs.toFixed(0).padStart(5)}s  ${name}${ok ? '' : `  (exit ${code}${signal ? ` ${signal}` : ''}${timedOut ? ', timed out' : ''}${ranOne ? '' : ', no single test case ran'})`}`);
      resolve();
    });
  });
}

let next = 0;
async function worker() {
  while (next < queue.length) await runOne(queue[next++]);
}
await Promise.all(Array.from({ length: Math.min(jobs, queue.length) }, worker));

const failed = results.filter((r) => !r.ok);
const mins = ((Date.now() - t0) / 60000).toFixed(1);
for (const f of failed) {
  console.log(`\n===== FAILED -${f.cpu}: ${f.name} (exit ${f.code}) =====`);
  console.log(f.out.split(/\r?\n/).slice(-40).join('\n'));
}
for (const cpu of cpus) {
  const r = results.filter((x) => x.cpu === cpu);
  const slow = [...r].sort((a, b) => b.secs - a.secs)[0];
  console.log(`[sde] -${cpu}: ${r.filter((x) => x.ok && !x.skipped).length}/${r.length} passed, ${r.filter((x) => x.skipped).length} skipped (slowest ${slow ? `${slow.secs.toFixed(0)} s: ${slow.name}` : '-'})`);
}
console.log(failed.length === 0 ? `[sde] all passed in ${mins} min` : `[sde] ${failed.length} FAILED (${mins} min)`);
process.exit(failed.length === 0 ? 0 : 1);
