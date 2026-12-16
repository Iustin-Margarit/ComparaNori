import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { FuseV1Options, FuseVersion } from '@electron/fuses';

const ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

describe('Phase 11.1 + 11.2: Windows packaging, fuses, licenses & security policy', () => {
  it('electron-builder.yml configures asar, afterPack fuses hook, native addon, and licenses', () => {
    const yml = fs.readFileSync(path.join(ROOT, 'electron-builder.yml'), 'utf8');
    expect(yml).toMatch(/^asar:\s*true$/m);
    expect(yml).toMatch(/^afterPack:\s*scripts\/after-pack\.cjs$/m);
    expect(yml).toContain('from: native/build/Release/cnori_native.node');
    expect(yml).toContain('to: native/cnori_native.node');
    expect(yml).toContain('from: LICENSE');
    expect(yml).toContain('to: LICENSE');
    expect(yml).toContain('from: THIRD_PARTY_LICENSES.txt');
    expect(yml).toContain('to: THIRD_PARTY_LICENSES.txt');
    expect(fs.existsSync(path.join(ROOT, 'LICENSE'))).toBe(true);
    expect(fs.existsSync(path.join(ROOT, 'README.md'))).toBe(true);
    expect(yml).toContain('icon: assets/icon.ico');
    expect(yml).toContain('installerIcon: assets/icon.ico');
    expect(yml).toContain('uninstallerIcon: assets/icon.ico');
    expect(yml).toContain('signExecutable: false');
    expect(yml).not.toContain('signAndEditExecutable: false');
    expect(yml).toContain('"!dist/**/*.map"');
    expect(yml).toContain('"!node_modules/**/*"');
    expect(yml).not.toContain('${target}');

    const ico = fs.readFileSync(path.join(ROOT, 'assets', 'icon.ico'));
    expect(ico.readUInt16LE(0)).toBe(0);
    expect(ico.readUInt16LE(2)).toBe(1);
    expect(ico.readUInt16LE(4)).toBeGreaterThanOrEqual(5);
    const png = fs.readFileSync(path.join(ROOT, 'assets', 'icon.png'));
    expect(png.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);
  });

  it('scripts/after-pack.cjs enforces all required Electron security fuses', () => {
    const afterPack = require(path.join(ROOT, 'scripts', 'after-pack.cjs')) as {
      (ctx: unknown): Promise<void>;
      PACKAGED_FUSES: Record<string | number, unknown>;
    };
    expect(typeof afterPack).toBe('function');
    const fuses = afterPack.PACKAGED_FUSES;
    expect(fuses.version).toBe(FuseVersion.V1);
    expect(fuses[FuseV1Options.RunAsNode]).toBe(false);
    expect(fuses[FuseV1Options.EnableCookieEncryption]).toBe(true);
    expect(fuses[FuseV1Options.EnableNodeOptionsEnvironmentVariable]).toBe(false);
    expect(fuses[FuseV1Options.EnableNodeCliInspectArguments]).toBe(false);
    expect(fuses[FuseV1Options.EnableEmbeddedAsarIntegrityValidation]).toBe(true);
    expect(fuses[FuseV1Options.OnlyLoadAppFromAsar]).toBe(true);
  });

  it('THIRD_PARTY_LICENSES.txt covers every bundled C++, npm runtime, and platform dependency', () => {
    const lic = fs.readFileSync(path.join(ROOT, 'THIRD_PARTY_LICENSES.txt'), 'utf8');
    for (const required of [
      'fast_float',
      'laz-perf',
      'lazperf-direct-input.patch',
      'Apache License',
      'node-addon-api',
      'node-api-headers',
      'React',
      'dockview',
      'lucide-react',
      'zustand',
      'Electron',
      'LICENSES.chromium.html',
    ]) {
      expect(lic).toContain(required);
    }
  });
});
