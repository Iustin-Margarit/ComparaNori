/**
 * Renders assets/icon.svg into assets/icon.png (512x512) and assets/icon.ico
 * (16, 24, 32, 48, 64, 128 as 32-bit BGRA DIB + 256 as PNG for full NSIS/Windows compatibility).
 *
 * Uses local Electron/Chromium for crisp subpixel SVG antialiasing.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

const ROOT = path.resolve(import.meta.dirname, '..');
const SVG_PATH = path.join(ROOT, 'assets', 'icon.svg');
const OUT_PNG = path.join(ROOT, 'assets', 'icon.png');
const OUT_ICO = path.join(ROOT, 'assets', 'icon.ico');

const require = createRequire(import.meta.url);
const electronBin = require('electron');

function rgbaToIcoDib(rgba, size) {
  const header = Buffer.alloc(40);
  const xorBytes = size * size * 4;
  const andRowStride = Math.ceil(size / 32) * 4;
  const andBytes = andRowStride * size;

  header.writeUInt32LE(40, 0);              // biSize
  header.writeInt32LE(size, 4);             // biWidth
  header.writeInt32LE(size * 2, 8);         // biHeight (XOR + AND)
  header.writeUInt16LE(1, 12);              // biPlanes
  header.writeUInt16LE(32, 14);             // biBitCount
  header.writeUInt32LE(0, 16);              // biCompression (BI_RGB)
  header.writeUInt32LE(xorBytes + andBytes, 20); // biSizeImage

  const xorBuf = Buffer.alloc(xorBytes);
  const andBuf = Buffer.alloc(andBytes);

  for (let y = 0; y < size; y++) {
    const srcRow = (size - 1 - y) * size * 4;
    const dstRow = y * size * 4;
    const andRow = y * andRowStride;
    for (let x = 0; x < size; x++) {
      const s = srcRow + x * 4;
      const d = dstRow + x * 4;
      const r = rgba[s];
      const g = rgba[s + 1];
      const b = rgba[s + 2];
      const a = rgba[s + 3];
      xorBuf[d] = b;
      xorBuf[d + 1] = g;
      xorBuf[d + 2] = r;
      xorBuf[d + 3] = a;
      if (a < 128) {
        andBuf[andRow + (x >> 3)] |= 0x80 >> (x & 7);
      }
    }
  }
  return Buffer.concat([header, xorBuf, andBuf]);
}

function buildIco(entries) {
  const count = entries.length;
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2); // ICON
  header.writeUInt16LE(count, 4);

  const dir = Buffer.alloc(count * 16);
  let offset = 6 + count * 16;
  for (let i = 0; i < count; i++) {
    const { size, data } = entries[i];
    const base = i * 16;
    dir.writeUInt8(size >= 256 ? 0 : size, base);
    dir.writeUInt8(size >= 256 ? 0 : size, base + 1);
    dir.writeUInt8(0, base + 2);
    dir.writeUInt8(0, base + 3);
    dir.writeUInt16LE(1, base + 4);
    dir.writeUInt16LE(32, base + 6);
    dir.writeUInt32LE(data.length, base + 8);
    dir.writeUInt32LE(offset, base + 12);
    offset += data.length;
  }
  return Buffer.concat([header, dir, ...entries.map((e) => e.data)]);
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-icon-'));
const userDataDir = path.join(tmpDir, 'userdata');
const outJson = path.join(tmpDir, 'frames.json');
const entryJs = path.join(tmpDir, 'render.cjs');

const helperSource = `
const fs = require('node:fs');
const { app, BrowserWindow } = require('electron');

const svgPath = process.env.CNORI_SVG;
const outJson = process.env.CNORI_OUT;
const sizes = [16, 24, 32, 48, 64, 128, 256, 512];

app.disableHardwareAcceleration();
app.whenReady().then(async () => {
  const svgText = fs.readFileSync(svgPath, 'utf8');
  const svgB64 = Buffer.from(svgText, 'utf8').toString('base64');
  const win = new BrowserWindow({
    width: 512,
    height: 512,
    show: false,
    webPreferences: { contextIsolation: false, nodeIntegration: false, offscreen: true },
  });
  await win.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent('<!doctype html><html><body></body></html>'));
  const frames = await win.webContents.executeJavaScript(\`
    new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const out = {};
        for (const s of \${JSON.stringify(sizes)}) {
          const c = document.createElement('canvas');
          c.width = s;
          c.height = s;
          const ctx = c.getContext('2d');
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.clearRect(0, 0, s, s);
          ctx.drawImage(img, 0, 0, s, s);
          const rgba = Array.from(ctx.getImageData(0, 0, s, s).data);
          const png = c.toDataURL('image/png').split(',')[1];
          out[s] = { rgba, png };
        }
        resolve(out);
      };
      img.onerror = (e) => reject(new Error('SVG load failed: ' + e));
      img.src = 'data:image/svg+xml;base64,\${svgB64}';
    })
  \`);
  fs.writeFileSync(outJson, JSON.stringify(frames));
  app.exit(0);
}).catch((err) => {
  console.error(err);
  app.exit(1);
});
`;

fs.writeFileSync(entryJs, helperSource, 'utf8');

try {
  const env = { ...process.env, CNORI_SVG: SVG_PATH, CNORI_OUT: outJson };
  delete env.ELECTRON_RUN_AS_NODE;
  execFileSync(electronBin, [entryJs, `--user-data-dir=${userDataDir}`], {
    env,
    stdio: 'inherit',
  });

  const frames = JSON.parse(fs.readFileSync(outJson, 'utf8'));
  const png512 = Buffer.from(frames['512'].png, 'base64');
  fs.writeFileSync(OUT_PNG, png512);

  const icoEntries = [16, 24, 32, 48, 64, 128, 256].map((size) => {
    const f = frames[String(size)];
    if (size === 256) {
      return { size, data: Buffer.from(f.png, 'base64') };
    }
    return { size, data: rgbaToIcoDib(Buffer.from(f.rgba), size) };
  });

  const icoBuf = buildIco(icoEntries);
  fs.writeFileSync(OUT_ICO, icoBuf);
  console.log(
    `Generated ${path.relative(ROOT, OUT_PNG)} (${(png512.length / 1024).toFixed(1)} KB) and ` +
      `${path.relative(ROOT, OUT_ICO)} (${(icoBuf.length / 1024).toFixed(1)} KB, ${icoEntries.length} sizes)`
  );
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
