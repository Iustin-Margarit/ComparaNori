/**
 * ComparaNori native host — Electron utilityProcess entry (ADR-0001).
 *
 * The ONLY process that loads cnori_native.node. Serves engine RPCs from renderer MessagePorts
 * (rpc.ts), enforces main-issued path grants (ADR-0001 §4a), and binds UI jobs to native
 * cancellation tokens + progress callbacks (H-02 / H-03). Its JS thread must never block on heavy
 * native work: every heavy export is an AsyncWorker (H-04), so cancel messages are serviced promptly.
 */
import type { MessagePortMain } from 'electron';
import type { EngineRequest, HostControlReply, HostControlRequest } from '@shared/engineProtocol';
import { getLoadedAddonPath, loadNativeAddon, type NativeAddonModule } from './loadAddon';
import { createEngineServer, type EngineServer } from './rpc';

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function attachRendererPort(server: EngineServer, port: MessagePortMain): void {
  port.on('message', (ev) => {
    void server.handle(port, ev.data as EngineRequest);
  });
  // On 'close' (renderer reload/close) in-flight jobs run to completion; their replies are dropped.
  port.start();
}

function sendToMain(msg: HostControlReply): void {
  process.parentPort.postMessage(msg);
}

function main(): void {
  let native: NativeAddonModule;
  try {
    native = loadNativeAddon();
  } catch (err) {
    sendToMain({ kind: 'fatal', error: `Failed to load native addon: ${errorMessage(err)}` });
    setTimeout(() => process.exit(1), 50);
    return;
  }
  // 12.1a: before anything is loaded, so no id of a crashed engine can name an object of this one.
  native.setIdBase(Number(process.env.CNORI_ID_BASE) || 0);
  // H-27b3: main creates the cache folder and passes it in the environment.
  const server = createEngineServer(native, {
    cacheDir: process.env.CNORI_CACHE_DIR || undefined,
    onWriting: (active) => sendToMain({ kind: 'writing', active }),
  });

  process.parentPort.on('message', (ev) => {
    const msg = ev.data as HostControlRequest;
    switch (msg?.kind) {
      case 'grant':
        server.grant(msg.path, msg.mode);
        sendToMain({ kind: 'ack', reqId: msg.reqId });
        break;
      case 'revoke-all':
        server.revokeAll();
        sendToMain({ kind: 'ack', reqId: msg.reqId });
        break;
      case 'stop-writing':
        server.stopWriting();
        break;
      case 'attach-renderer': {
        const port = ev.ports[0];
        if (port) attachRendererPort(server, port);
        break;
      }
      default:
        break;
    }
  });

  sendToMain({
    kind: 'ready',
    systemInfo: native.getSystemInfo(),
    addonPath: getLoadedAddonPath() ?? '',
    pid: process.pid,
  });
}

process.on('uncaughtException', (err) => {
  console.error('[native-host] uncaught exception:', err);
  process.exit(1);
});

main();
