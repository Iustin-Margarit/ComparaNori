/**
 * BL-077 review: resolves after one macrotask turn, so pending tasks (IPC replies such as tile
 * fetches, timers) run first. A MessageChannel round trip, not setTimeout(0), which browsers
 * clamp to 1-4 ms. A loop of awaits on already-settled promises never lets those tasks in.
 */
export function yieldToEventLoop(): Promise<void> {
  return new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => {
      ch.port1.close();
      resolve();
    };
    ch.port2.postMessage(null);
  });
}
