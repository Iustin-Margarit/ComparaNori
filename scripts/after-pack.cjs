// scripts/after-pack.cjs — electron-builder afterPack hook (Phase 11.1 / 11.2).
// Flips Electron security fuses on the packaged executable and verifies required
// resources (native addon + third-party license notices) are bundled cleanly.

'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { flipFuses, getCurrentFuseWire, FuseState, FuseVersion, FuseV1Options } = require('@electron/fuses');

const PACKAGED_FUSES = Object.freeze({
  version: FuseVersion.V1,
  [FuseV1Options.RunAsNode]: false,
  [FuseV1Options.EnableCookieEncryption]: true,
  [FuseV1Options.EnableNodeOptionsEnvironmentVariable]: false,
  [FuseV1Options.EnableNodeCliInspectArguments]: false,
  [FuseV1Options.EnableEmbeddedAsarIntegrityValidation]: true,
  [FuseV1Options.OnlyLoadAppFromAsar]: true,
});

function resolvePackagedBinary(context) {
  const { appOutDir, electronPlatformName, packager } = context;
  const productFilename = packager.appInfo.productFilename;
  if (electronPlatformName === 'win32') {
    return path.join(appOutDir, `${productFilename}.exe`);
  }
  if (electronPlatformName === 'darwin') {
    return path.join(appOutDir, `${productFilename}.app`);
  }
  const executableName = packager.executableName || productFilename;
  return path.join(appOutDir, executableName);
}

function resolveResourcesDir(context) {
  const { appOutDir, electronPlatformName, packager } = context;
  if (electronPlatformName === 'darwin') {
    return path.join(appOutDir, `${packager.appInfo.productFilename}.app`, 'Contents', 'Resources');
  }
  return path.join(appOutDir, 'resources');
}

async function afterPack(context) {
  const resourcesDir = resolveResourcesDir(context);
  const requiredResources = [
    path.join(resourcesDir, 'app.asar'),
    path.join(resourcesDir, 'native', 'cnori_native.node'),
    path.join(resourcesDir, 'THIRD_PARTY_LICENSES.txt'),
  ];
  for (const filePath of requiredResources) {
    if (!fs.existsSync(filePath)) {
      throw new Error(`[afterPack] Required packaged resource missing: ${filePath}`);
    }
  }

  const exePath = resolvePackagedBinary(context);
  if (!fs.existsSync(exePath)) {
    throw new Error(`[afterPack] Packaged executable not found: ${exePath}`);
  }

  console.log(`[afterPack] Flipping Electron security fuses on ${exePath}`);
  await flipFuses(exePath, { ...PACKAGED_FUSES });

  const wire = await getCurrentFuseWire(exePath);
  for (const [key, expectedBool] of Object.entries(PACKAGED_FUSES)) {
    if (key === 'version') continue;
    const expectedState = expectedBool ? FuseState.ENABLE : FuseState.DISABLE;
    const actualState = wire[key];
    if (actualState !== expectedState) {
      throw new Error(
        `[afterPack] Fuse ${key} verification failed: expected ${expectedState}, got ${actualState}`
      );
    }
  }
  console.log('[afterPack] Electron fuses verified OK.');
}

afterPack.PACKAGED_FUSES = PACKAGED_FUSES;
module.exports = afterPack;
