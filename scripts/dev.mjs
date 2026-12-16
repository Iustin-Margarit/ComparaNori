import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);
const electronExe = require('electron');

// Build main & preload first
const buildMain = spawn(process.execPath, [path.join(rootDir, 'scripts/build-electron.mjs')], {
  cwd: rootDir,
  stdio: 'inherit',
});
await new Promise((resolve, reject) => {
  buildMain.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`build-electron failed (${code})`))));
});

const server = await createServer({
  configFile: path.join(rootDir, 'vite.config.ts'),
});
await server.listen();
const devUrl = server.resolvedUrls?.local?.[0] ?? 'http://localhost:5173';
console.log(`[dev] Vite dev server running at ${devUrl}`);

const env = {
  ...process.env,
  CNORI_DEV_SERVER_URL: devUrl,
};
delete env.ELECTRON_RUN_AS_NODE;

const electronProc = spawn(electronExe, ['.'], {
  cwd: rootDir,
  stdio: 'inherit',
  env,
});

electronProc.on('exit', async (code) => {
  await server.close();
  process.exit(code ?? 0);
});
