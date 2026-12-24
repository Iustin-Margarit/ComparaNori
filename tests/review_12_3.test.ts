/** Phase 12.3b-1: review of the tutorial and the User Guide (F-01 to F-03). */
import { readFileSync } from 'node:fs';
import { beforeEach, describe, expect, it } from 'vitest';
import { handleAppKeyDown } from '@ui/shortcuts';
import { useToolStore } from '@ui/stores/toolStore';

const src = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const esc = (defaultPrevented: boolean) =>
  handleAppKeyDown({ key: 'Escape', ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented, preventDefault: () => {} });

describe('F-01: a file given at the start is known before the page asks', () => {
  it('main waits for the command line before it answers', () => {
    const main = src('main/index.ts');
    const handler = main.slice(main.indexOf('IPC_CHANNELS.CONSUME_LAUNCH_FILES'));
    expect(handler.indexOf('await launchFilesReady')).toBeGreaterThan(0);
    expect(handler.indexOf('await launchFilesReady')).toBeLessThan(handler.indexOf('pendingLaunchFiles.splice'));
    // Set before the window exists, so no page can ask earlier.
    const start = main.slice(main.indexOf('app.whenReady()'));
    expect(start.indexOf('launchFilesReady = resolveAndGrantLaunchFiles(process.argv)')).toBeGreaterThan(0);
    expect(start.indexOf('launchFilesReady = ')).toBeLessThan(start.indexOf('createMainWindow()'));
  });
});

describe('F-03: an Esc that closed something is used up', () => {
  beforeEach(() => useToolStore.getState().resetToolStore());

  it('does not also end the active tool', () => {
    useToolStore.getState().setActiveTool('measure-2pt');
    expect(esc(true)).toBe(false);
    expect(useToolStore.getState().activeTool).toBe('measure-2pt');
    expect(esc(false)).toBe(true);
    expect(useToolStore.getState().activeTool).toBe('navigate');
  });

  it.each(['ui/components/StatusBar.tsx', 'ui/components/ui/ColorRampPicker.tsx', 'ui/components/ui/ContextMenu.tsx'])('%s marks it as used', (file) => {
    const text = src(file);
    const at = text.search(/e\.key [!=]== 'Escape'/);
    expect(text.slice(at, at + 90)).toContain('e.preventDefault()');
  });
});
