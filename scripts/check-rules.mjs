#!/usr/bin/env node
// scripts/check-rules.mjs — mechanical guard for ComparaNori hard rules (AGENTS.md §2a).
//
// Ratchet semantics:
//   - Each rule has a `baseline` = number of KNOWN violations at the time the rule was added,
//     plus the Phase 7.5 hardening ID (`fix`) that will remove them.
//   - count > baseline  -> FAIL (a new violation was introduced).
//   - count < baseline  -> FAIL (a violation was fixed: lower `baseline` here in the same commit,
//                                so the improvement is locked in and cannot silently regress).
//   - Rules with baseline 0 are fully enforced.
//
// Run: `npm run check:rules` (also executed by vitest via tests/rules.test.ts).

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function walk(dir, exts, out = []) {
  const abs = path.join(ROOT, dir);
  if (!fs.existsSync(abs)) return out;
  for (const entry of fs.readdirSync(abs, { withFileTypes: true })) {
    const rel = path.posix.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'node_modules' || entry.name === 'build' || entry.name === 'out') continue;
      walk(rel, exts, out);
    } else if (exts.some((e) => entry.name.endsWith(e))) {
      out.push(rel);
    }
  }
  return out;
}

const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf8');

/** Count regex matches across files; returns [{file, line, text}]. */
function grep(files, regex) {
  const hits = [];
  for (const f of files) {
    const lines = read(f).split(/\r?\n/);
    lines.forEach((text, i) => {
      if (regex.test(text)) hits.push({ file: f, line: i + 1, text: text.trim() });
    });
  }
  return hits;
}

/** Finds `name(` calls and returns their top-level argument lists (handles nested parens). */
function callArgs(src, name) {
  const calls = [];
  const re = new RegExp(`\\b${name}\\s*\\(`, 'g');
  let m;
  while ((m = re.exec(src)) !== null) {
    let depth = 1;
    let i = re.lastIndex;
    let cur = '';
    const args = [];
    for (; i < src.length && depth > 0; i++) {
      const c = src[i];
      if (c === '(') { depth++; cur += c; continue; }
      if (c === ')') { depth--; if (depth > 0) cur += c; continue; }
      if (c === ',' && depth === 1) { args.push(cur.trim()); cur = ''; continue; }
      cur += c;
    }
    args.push(cur.trim());
    const line = src.slice(0, m.index).split('\n').length;
    calls.push({ args, line });
  }
  return calls;
}

const NATIVE_SRC = () => walk('native/src', ['.cpp', '.hpp', '.h']);
const TS_SRC = () => walk('src', ['.ts', '.tsx']);

export const RULES = [
  {
    id: 'no-global-isa-flags',
    fix: 'AGENTS §1 ISA rule',
    baseline: 0,
    why: 'Global /arch:AVX2 or -march=native makes the whole binary SIGILL on old CPUs. ISA flags go on per-file set_source_files_properties only.',
    check: () =>
      grep(['native/CMakeLists.txt'], /(add_compile_options|CMAKE_CXX_FLAGS|CMAKE_C_FLAGS|target_compile_options)[^#]*(arch:AVX|-march=|-mavx|-mfma|-mbmi)/),
  },
  {
    id: 'no-external-arraybuffer',
    fix: 'AGENTS §2.5 V8 sandbox rule',
    baseline: 0,
    why: 'Electron forbids external ArrayBuffers; allocate with Napi::ArrayBuffer::New(env, byteLen) and write into ab.Data().',
    check: () =>
      NATIVE_SRC()
        .flatMap((f) => callArgs(read(f), 'Napi::ArrayBuffer::New').map((c) => ({ file: f, ...c })))
        .filter((c) => c.args.length > 2)
        .map((c) => ({ file: c.file, line: c.line, text: `Napi::ArrayBuffer::New(${c.args.join(', ')})` })),
  },
  {
    id: 'no-capped-radius-search',
    fix: 'H-10',
    baseline: 0,
    why: 'radius_search(..., max_out) returns the FIRST N found, not the nearest N — it silently biases normals, features and M3C2. Use full radius results or knn_search.',
    check: () =>
      NATIVE_SRC()
        .filter((f) => !f.endsWith('kdtree.cpp'))
        .flatMap((f) => callArgs(read(f), 'radius_search').map((c) => ({ file: f, ...c })))
        .filter((c) => c.args.length >= 7 && !/^0u?$/.test(c.args[6]))
        .map((c) => ({ file: c.file, line: c.line, text: `max_out=${c.args[6]}` })),
  },
  {
    id: 'no-std-calls-in-isa-tus',
    fix: 'H-25',
    baseline: 0,
    why: 'Inline/template std:: functions instantiated in an /arch:AVX2 TU can be COMDAT-folded into baseline code by the linker and SIGILL on old CPUs. Use intrinsics or local static helpers in ISA TUs.',
    check: () =>
      grep(
        walk('native/src', ['.cpp']).filter((f) => /_(avx2|avx512|sse42)\.cpp$/.test(f)),
        /std::(?!numeric_limits)\w+\s*[<(]/,
      ),
  },
  {
    id: 'no-unsafe-webgpu-switch',
    fix: 'H-21',
    baseline: 0,
    why: 'enable-unsafe-webgpu turns on unvetted GPU code paths on end-user machines; WebGPU is enabled by default in Electron 35 on supported GPUs.',
    check: () => grep(walk('src/main', ['.ts']), /enable-unsafe-webgpu/),
  },
  {
    id: 'no-file-path-property',
    fix: 'H-23',
    baseline: 0,
    why: 'File.path was removed in Electron 32 — drag-and-drop silently yields no paths. Use webUtils.getPathForFile() via preload.',
    check: () => grep(TS_SRC(), /File\s*&\s*\{\s*path|\(\s*\w+\s+as\s+any\s*\)\.path\b/),
  },
  {
    id: 'electron-window-hardening',
    fix: 'H-23',
    baseline: 0,
    why: 'Renderers run sandboxed and context-isolated; main blocks window.open, navigation, <webview> and stray permissions, and every IPC handler goes through handle() in src/main/index.ts, which checks the sender frame (Electron security checklist).',
    check: () => {
      const files = walk('src/main', ['.ts']);
      const hits = grep(
        files,
        /\b(nodeIntegration|nodeIntegrationInWorker|nodeIntegrationInSubFrames|webviewTag|allowRunningInsecureContent|experimentalFeatures)\s*:\s*true\b|\b(contextIsolation|sandbox|webSecurity)\s*:\s*false\b/,
      );
      // Raw ipcMain registrations: only the sender-checking wrapper may call ipcMain directly.
      hits.push(
        ...grep(files, /\bipcMain\.(handle|handleOnce|on|once)\s*\(/).filter(
          (h) => !(h.file === 'src/main/index.ts' && h.text.startsWith('ipcMain.handle(channel, (event, ...args) =>')),
        ),
      );
      const main = files.includes('src/main/index.ts') ? read('src/main/index.ts') : '';
      for (const required of ['setWindowOpenHandler', "'will-navigate'", "'will-frame-navigate'", "'will-attach-webview'", 'setPermissionRequestHandler', 'setPermissionCheckHandler', 'isTrustedIpcSender(']) {
        if (!main.includes(required)) hits.push({ file: 'src/main/index.ts', line: 0, text: `missing ${required}` });
      }
      return hits;
    },
  },
  {
    id: 'no-hardcoded-job-progress',
    fix: 'H-03',
    baseline: 0,
    why: 'Job progress must come from native progress callbacks, not fake constants.',
    check: () => grep(walk('src/ui', ['.ts', '.tsx']), /progress:\s*0\.\d+/),
  },
  {
    id: 'utf8-file-paths',
    fix: 'H-35',
    baseline: 0,
    why: 'Paths from N-API are UTF-8. std::fstream(std::string) and std::filesystem::path(std::string) use the ANSI code page on MSVC, so non-ASCII folders (e.g. ă, ș, ț) break. Open files via utf8_path(...), StagedFile::temp_path() for writers (cnori/file_io.hpp), or MappedFile.',
    check: () =>
      grep(NATIVE_SRC(), /std::(i|o)?fstream\s+\w+\(/).filter((h) => !/utf8_path\(|temp_path\(\)|\bbin_path\b/.test(h.text)),
  },
  {
    id: 'native-addon-only-in-native-host',
    fix: 'H-01',
    baseline: 0,
    why: 'The native engine must run in the Electron utilityProcess (src/native-host/), never in the main process or renderer (ADR-0001). Counts files outside src/native-host/ containing a cnori_native.node path string literal (comments are ignored).',
    check: () =>
      TS_SRC()
        .filter((f) => !f.startsWith('src/native-host/'))
        .flatMap((f) => grep([f], /['"`][^'"`\n]*cnori_native\.node['"`]/)),
  },
];

export function runRules({ verbose = false } = {}) {
  const results = RULES.map((r) => {
    const hits = r.check();
    const status = hits.length > r.baseline ? 'NEW_VIOLATION' : hits.length < r.baseline ? 'LOWER_BASELINE' : 'OK';
    return { ...r, hits, count: hits.length, status };
  });
  const failed = results.filter((r) => r.status !== 'OK');
  const lines = [];
  for (const r of results) {
    const tag = r.status === 'OK' ? (r.baseline === 0 ? 'ok      ' : 'ratchet ') : 'FAIL    ';
    lines.push(`${tag} ${r.id.padEnd(34)} ${String(r.count).padStart(3)} / baseline ${r.baseline}  (${r.fix})`);
    if (r.status === 'NEW_VIOLATION' || verbose) {
      if (r.status === 'NEW_VIOLATION') lines.push(`         -> ${r.why}`);
      for (const h of r.hits) lines.push(`           ${h.file}:${h.line}  ${h.text.slice(0, 140)}`);
    }
    if (r.status === 'LOWER_BASELINE') {
      lines.push(`         -> Violations dropped to ${r.count}. Set baseline: ${r.count} for '${r.id}' in scripts/check-rules.mjs.`);
    }
  }
  return { ok: failed.length === 0, report: lines.join('\n'), results };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const { ok, report } = runRules({ verbose: process.argv.includes('--verbose') });
  console.log(report);
  if (!ok) {
    console.error('\ncheck-rules: FAILED (see AGENTS.md §2a and PLAN.md Phase 7.5)');
    process.exit(1);
  }
  console.log('\ncheck-rules: OK');
}
