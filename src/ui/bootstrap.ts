// Must be the first import of the renderer entry: installs `window.cnori` (ADR-0001 engine client)
// before any UI module can call it. Calls made before the engine port arrives are queued.
import { installCnoriApi } from './engineClient';

installCnoriApi(window);
