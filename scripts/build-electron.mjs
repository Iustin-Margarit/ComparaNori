import esbuild from 'esbuild';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const sharedOptions = {
  bundle: true,
  platform: 'node',
  target: 'node22',
  format: 'cjs',
  sourcemap: true,
  external: ['electron', '*.node'],
  logLevel: 'info',
};

await Promise.all([
  esbuild.build({
    ...sharedOptions,
    entryPoints: [path.join(rootDir, 'src/main/index.ts')],
    outfile: path.join(rootDir, 'dist/main/index.js'),
  }),
  esbuild.build({
    ...sharedOptions,
    entryPoints: [path.join(rootDir, 'src/preload/index.ts')],
    outfile: path.join(rootDir, 'dist/preload/index.js'),
  }),
  // ADR-0001: native engine utilityProcess (the only bundle that loads cnori_native.node)
  esbuild.build({
    ...sharedOptions,
    entryPoints: [path.join(rootDir, 'src/native-host/index.ts')],
    outfile: path.join(rootDir, 'dist/native-host/index.js'),
  }),
]);
