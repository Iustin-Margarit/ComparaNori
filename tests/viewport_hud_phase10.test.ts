import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { shouldShowWelcomeOverlay } from '../src/ui/components/viewport/WelcomeOverlay';

describe('Phase 10.4 — Hero Viewport HUD & WelcomeOverlay', () => {
  it('WelcomeOverlay only shows when scene is empty and never in smoke mode', () => {
    expect(shouldShowWelcomeOverlay(0, false)).toBe(true);
    expect(shouldShowWelcomeOverlay(0, true)).toBe(false);
    expect(shouldShowWelcomeOverlay(1, false)).toBe(false);
    expect(shouldShowWelcomeOverlay(3, true)).toBe(false);
  });

  it('Docked ViewStrip & MainToolbar have zero circular imports from @ui/App', () => {
    for (const rel of [
      'src/ui/components/viewport/ViewStrip.tsx',
      'src/ui/components/MainToolbar.tsx',
      'src/ui/components/TitleBar.tsx',
    ]) {
      const src = readFileSync(path.resolve(process.cwd(), rel), 'utf8');
      expect(src).not.toMatch(/from\s+['"]@ui\/App['"]/);
    }
  });
});
