import { describe, expect, it } from 'vitest';
import { filterPaletteActions } from '../src/ui/components/CommandPalette';

describe('Phase 10.7 — Spotlight Command Palette ranking & filtering', () => {
  const sampleActions = [
    { id: 'entity-1', category: 'Entity', label: 'Jump to highway_scan.laz', keywords: 'pointcloud select focus' },
    { id: 'theme-light', category: 'Theme', label: 'Switch Theme: Studio Light', keywords: 'light daylight appearance' },
    { id: 'theme-paper', category: 'Theme', label: 'Switch Theme: Paper', keywords: 'light warm appearance' },
    { id: 'theme-obs', category: 'Theme', label: 'Switch Theme: Obsidian', keywords: 'dark studio appearance' },
    { id: 'wb-gis', category: 'Workbench', label: 'Workbench: GIS & Mesh', keywords: '' },
    { id: 'open-file', category: 'File', label: 'Open Point Cloud / Mesh / .cnori…', keywords: '' },
    { id: 'sor', category: 'Filter', label: 'Filter: SOR Statistical Outlier Removal', keywords: '' },
  ];

  it('returns all items when query is empty or whitespace', () => {
    expect(filterPaletteActions(sampleActions, '')).toHaveLength(sampleActions.length);
    expect(filterPaletteActions(sampleActions, '   ')).toHaveLength(sampleActions.length);
  });

  it('matches light themes via both label and keywords', () => {
    const res = filterPaletteActions(sampleActions, 'light');
    expect(res.map((a) => a.id)).toContain('theme-light');
    expect(res.map((a) => a.id)).toContain('theme-paper');
    expect(res.map((a) => a.id)).not.toContain('theme-obs');
    // Label substring match ("Studio Light") ranks ahead of keyword-only match ("Paper").
    expect(res[0].id).toBe('theme-light');
  });

  it('supports multi-token search across category + label and ranks entity quick-jump', () => {
    const ent = filterPaletteActions(sampleActions, 'highway laz');
    expect(ent).toHaveLength(1);
    expect(ent[0].id).toBe('entity-1');

    const wb = filterPaletteActions(sampleActions, 'workbench gis');
    expect(wb).toHaveLength(1);
    expect(wb[0].id).toBe('wb-gis');
  });
});
