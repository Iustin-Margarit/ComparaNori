#!/usr/bin/env node
// H-25 / AGENTS §2a.7: no shareable machine code may leave an ISA translation unit.
//
// Inline functions (std:: templates, our own header inlines and methods) that the compiler does not
// fully inline are emitted as COMDAT sections, one copy per object file. The linker keeps ONE copy
// for the whole binary — possibly the copy compiled with /arch:AVX2 inside an *_avx2.cpp TU — and
// baseline code then calls AVX-encoded instructions and dies with SIGILL on pre-AVX CPUs.
// The regex ratchet in check-rules.mjs cannot see these; this script inspects the built objects:
// every external function an ISA object defines in a substitutable COMDAT fails the check (data such as constants
// is harmless, and so are our unique `*_avx2` entry points and `static` helpers).
//
// Usage: node scripts/check-isa-objects.mjs [Release|Debug|RelWithDebInfo]   (MSVC builds only)

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = process.argv[2] ?? 'Release';
const ISA_OBJ = /_(avx2|avx512|sse42)\.cpp\.obj$/i;

function findDumpbin() {
  const vswhere = path.join(process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)', 'Microsoft Visual Studio', 'Installer', 'vswhere.exe');
  if (!fs.existsSync(vswhere)) return null;
  const vs = execFileSync(vswhere, ['-all', '-products', '*', '-property', 'installationPath'], { encoding: 'utf8' })
    .split(/\r?\n/)
    .find((l) => l.trim());
  if (!vs) return null;
  const msvc = path.join(vs.trim(), 'VC', 'Tools', 'MSVC');
  if (!fs.existsSync(msvc)) return null;
  for (const ver of fs.readdirSync(msvc).sort().reverse()) {
    const exe = path.join(msvc, ver, 'bin', 'Hostx64', 'x64', 'dumpbin.exe');
    if (fs.existsSync(exe)) return exe;
  }
  return null;
}

function walk(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (ISA_OBJ.test(e.name)) out.push(p);
  }
  return out;
}

/**
 * Shareable functions in a `dumpbin /symbols` listing: [{ section, symbol, selection }].
 *
 * Shareable = an EXTERNAL function symbol defined in a COMDAT section whose selection lets the
 * linker substitute another object's copy (pick any / same size / exact match / largest). Our own
 * entry points are COMDATs too under /Gy, but with selection "no duplicates" (a unique definition,
 * never substituted); `static` / anonymous-namespace helpers are Static symbols (internal linkage).
 */
export function shareableFunctions(symbolsText) {
  const lines = symbolsText.split(/\r?\n/);
  const selection = new Map(); // section number -> selection text
  for (let i = 0; i + 1 < lines.length; ++i) {
    const sec = /^[0-9A-F]+ [0-9A-F]+ SECT([0-9A-F]+)\s+notype\s+Static\s+\|\s+\S+/.exec(lines[i]);
    const aux = /selection\s+(\d+)\s+\(([^)]*)\)/.exec(lines[i + 1]);
    if (sec && aux && !selection.has(sec[1])) selection.set(sec[1], `${aux[1]} (${aux[2]})`);
  }
  const found = [];
  for (const line of lines) {
    const m = /^[0-9A-F]+ [0-9A-F]+ SECT([0-9A-F]+)\s+notype \(\)\s+External\s+\|\s+(.+)$/.exec(line);
    if (!m) continue;
    const sel = selection.get(m[1]);
    if (sel && !/^1 /.test(sel) && !/^5 /.test(sel)) found.push({ section: `SECT${m[1]}`, symbol: m[2].trim(), selection: sel });
  }
  return found;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  if (process.platform !== 'win32') {
    console.log('check-isa-objects: skipped (MSVC objects only; GCC/Clang: check weak symbols with nm)');
    process.exit(0);
  }
  const dumpbin = findDumpbin();
  if (!dumpbin) {
    console.error('check-isa-objects: dumpbin.exe not found (Visual Studio Build Tools)');
    process.exit(2);
  }
  const objs = walk(path.join(ROOT, 'native', 'build', config, 'CMakeFiles')).filter((p) => !/[\\/]_deps[\\/]/.test(p));
  if (objs.length === 0) {
    console.error(`check-isa-objects: no ISA objects under native/build/${config} (build first)`);
    process.exit(2);
  }
  let bad = 0;
  for (const obj of objs) {
    const text = execFileSync(dumpbin, ['/symbols', obj], { encoding: 'utf8', maxBuffer: 64 << 20 });
    const hits = shareableFunctions(text);
    const rel = path.relative(ROOT, obj);
    console.log(`${hits.length === 0 ? 'ok  ' : 'FAIL'} ${rel}: ${hits.length} shareable function(s)`);
    for (const h of hits) console.log(`       [${h.selection}] ${h.symbol}`);
    bad += hits.length;
  }
  if (bad > 0) {
    console.error(
      '\ncheck-isa-objects: FAILED — an ISA TU emits shareable (COMDAT) code. Make the helper `static` / anonymous-namespace,' +
        ' force-inline it, or replace the std:: / header-inline call with intrinsics (AGENTS §2a.7).'
    );
    process.exit(1);
  }
  console.log('\ncheck-isa-objects: OK');
}
