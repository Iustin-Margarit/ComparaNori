import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';
import { contentSecurityPolicy } from './src/shared/security';

const DEV_PORT = 5173;

/**
 * H-23: the renderer's Content-Security-Policy as a <meta> (file:// pages get no response headers
 * to rewrite). The production policy forbids inline script and eval; the dev server variant also
 * allows the React-refresh preamble, Vite's injected <style>s and the HMR websocket.
 */
function cspMeta(): Plugin {
  return {
    name: 'cnori-csp-meta',
    transformIndexHtml(_html, ctx) {
      const csp = ctx.server
        ? contentSecurityPolicy('development', process.env.CNORI_DEV_SERVER_URL ?? `http://localhost:${DEV_PORT}`)
        : contentSecurityPolicy('production');
      return [{ tag: 'meta', attrs: { 'http-equiv': 'Content-Security-Policy', content: csp }, injectTo: 'head-prepend' }];
    },
  };
}

export default defineConfig({
  plugins: [react(), cspMeta()],
  root: path.resolve(__dirname, 'src/ui'),
  base: './',
  resolve: {
    alias: {
      '@shared': path.resolve(__dirname, 'src/shared'),
      '@engine': path.resolve(__dirname, 'src/engine'),
      '@ui': path.resolve(__dirname, 'src/ui'),
    },
  },
  build: {
    outDir: path.resolve(__dirname, 'dist/renderer'),
    emptyOutDir: true,
    target: 'es2022',
    sourcemap: true,
  },
  server: {
    port: DEV_PORT,
    strictPort: true,
  },
});
