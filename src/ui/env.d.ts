import type { CnoriBridgeApi } from '@shared/ipc';
import type { ShellApi } from '@shared/engineProtocol';

declare global {
  interface Window {
    /** Full API: preload shell + direct native-engine client (installed by src/ui/bootstrap.ts). */
    cnori: CnoriBridgeApi;
    /** Raw preload shell API (dialogs, smoke harness, drops). Prefer `window.cnori`. */
    cnoriShell: ShellApi;
  }
}

export {};
