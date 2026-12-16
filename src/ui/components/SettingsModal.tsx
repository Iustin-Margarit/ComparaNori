import React, { useEffect, useState } from 'react';
import { backdropDismissProps } from '@ui/components/ui/backdropDismiss';
import {
  Check,
  Database,
  Keyboard,
  LayoutGrid,
  Monitor,
  Palette,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { APP_NAME } from '@shared/appIdentity';
import { useSceneStore } from '@ui/stores/sceneStore';
import {
  ACCENT_LIST,
  THEME_BY_ID,
  THEME_LIST,
  VIEWPORT_BG_LIST,
  isLightTheme,
  useUiPrefsStore,
  type AccentId,
  type ThemeId,
  type ViewportBgPreset,
} from '@ui/stores/uiPrefsStore';
import { requestViewportRemount } from '@ui/actions/workspaceActions';
import { SegmentedControl, SliderField, ToggleSwitch } from '@ui/components/ui';

export interface SettingsModalProps {
  onResetLayout: () => void;
}

const SHORTCUT_ITEMS: readonly { cat: string; label: string; keys: string }[] = [
  { cat: 'General', label: 'User Guide (Help)', keys: 'F1' },
  { cat: 'General', label: 'Command Palette', keys: 'Ctrl+K' },
  { cat: 'General', label: 'Settings', keys: 'Ctrl+,' },
  { cat: 'General', label: 'Open Cloud / Mesh', keys: 'Ctrl+O' },
  { cat: 'General', label: 'Save Selected As (LAS, E57, PLY…)', keys: 'Ctrl+S' },
  { cat: 'General', label: 'Zen Mode (Focus 3D)', keys: 'F11 / Ctrl+Shift+F' },
  { cat: 'Edit', label: 'Undo', keys: 'Ctrl+Z' },
  { cat: 'Edit', label: 'Redo', keys: 'Ctrl+Y' },
  { cat: 'Edit', label: 'Transform Modal', keys: 'Ctrl+T' },
  { cat: 'Edit', label: 'Rename Selected', keys: 'F2' },
  { cat: 'Edit', label: 'Toggle Visibility', keys: 'H' },
  { cat: 'Edit', label: 'Delete Selected', keys: 'Del' },
  { cat: 'Camera', label: 'Fit to Selection / Scene', keys: 'F' },
  { cat: 'Camera', label: 'Perspective / Ortho', keys: 'P' },
  { cat: 'Camera', label: 'Standard Views (Iso..Back)', keys: '1 – 6' },
  { cat: 'Camera', label: 'Fly Camera', keys: 'W A S D / Q E' },
  { cat: 'Tools', label: 'Gizmo Move / Rotate / Scale', keys: 'G / R / S' },
  { cat: 'Tools', label: 'Exit Active Tool', keys: 'Esc' },
];

function fmtBytes(bytes: number): string {
  if (bytes <= 0) return '0 B';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

function rgbCss(rgb: readonly [number, number, number]): string {
  return `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)})`;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ onResetLayout }) => {
  const open = useUiPrefsStore((s) => s.settingsOpen);
  const setOpen = useUiPrefsStore((s) => s.setSettingsOpen);
  const tab = useUiPrefsStore((s) => s.settingsTab);
  const setTab = useUiPrefsStore((s) => s.setSettingsTab);

  const theme = useUiPrefsStore((s) => s.theme);
  const accent = useUiPrefsStore((s) => s.accent);
  const density = useUiPrefsStore((s) => s.density);
  const viewportBgPreset = useUiPrefsStore((s) => s.viewportBgPreset);
  const showTelemetryHud = useUiPrefsStore((s) => s.showTelemetryHud);
  const showControlsHint = useUiPrefsStore((s) => s.showControlsHint);
  const loadSampleOnStartup = useUiPrefsStore((s) => s.loadSampleOnStartup);

  const setTheme = useUiPrefsStore((s) => s.setTheme);
  const setAccent = useUiPrefsStore((s) => s.setAccent);
  const setDensity = useUiPrefsStore((s) => s.setDensity);
  const setViewportBgPreset = useUiPrefsStore((s) => s.setViewportBgPreset);
  const setShowTelemetryHud = useUiPrefsStore((s) => s.setShowTelemetryHud);
  const setShowControlsHint = useUiPrefsStore((s) => s.setShowControlsHint);
  const setLoadSampleOnStartup = useUiPrefsStore((s) => s.setLoadSampleOnStartup);
  const resetUiPrefs = useUiPrefsStore((s) => s.resetUiPrefs);

  const renderSettings = useSceneStore((s) => s.renderSettings);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);
  const preferredBackend = useSceneStore((s) => s.preferredBackend);
  const setPreferredBackend = useSceneStore((s) => s.setPreferredBackend);
  const sysInfo = useSceneStore((s) => s.sysInfo);
  const gpuInfo = useSceneStore((s) => s.gpuInfo);
  const stats = useSceneStore((s) => s.stats);

  const [recentCount, setRecentCount] = useState(0);
  const [shortcutFilter, setShortcutFilter] = useState('');

  useEffect(() => {
    if (!open) return;
    let alive = true;
    void window.cnori
      .getRecentFiles()
      .then((list) => {
        if (alive) setRecentCount(list.length);
      })
      .catch(() => {
        if (alive) setRecentCount(0);
      });

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      alive = false;
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open, setOpen]);

  if (!open) return null;

  const light = isLightTheme(theme);
  const activeAccentMeta = ACCENT_LIST.find((a) => a.id === accent) ?? ACCENT_LIST[0];
  const activeAccentHex = light ? activeAccentMeta.lightHex : activeAccentMeta.darkHex;
  const activeThemeMeta = THEME_BY_ID[theme];

  const filteredShortcuts = SHORTCUT_ITEMS.filter((s) => {
    const q = shortcutFilter.trim().toLowerCase();
    if (!q) return true;
    return (
      s.label.toLowerCase().includes(q) ||
      s.cat.toLowerCase().includes(q) ||
      s.keys.toLowerCase().includes(q)
    );
  });

  return (
    <div className="palette-backdrop" style={{ paddingTop: '6vh' }} {...backdropDismissProps(() => setOpen(false))}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`${APP_NAME} Settings`}
        className="settings-modal fui-reticle"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="settings-head">
          <span className="settings-title">Settings</span>
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 26, height: 26 }}
            aria-label="Close Settings"
            onClick={() => setOpen(false)}
          >
            <X size={15} />
          </button>
        </div>

        <div className="settings-body">
          <nav className="settings-nav" aria-label="Settings Categories">
            {(
              [
                { id: 'appearance', label: 'Appearance', icon: <Palette size={14} /> },
                { id: 'rendering', label: 'Rendering & GPU', icon: <Monitor size={14} /> },
                { id: 'memory', label: 'Memory & Data', icon: <Database size={14} /> },
                { id: 'shortcuts', label: 'Shortcuts', icon: <Keyboard size={14} /> },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                className={`settings-nav-item${tab === item.id ? ' active' : ''}`}
                onClick={() => setTab(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="settings-content">
            {tab === 'appearance' && (
              <>
                <div className="settings-group">
                  <div className="settings-group-title">Theme ({THEME_LIST.length} Curated Palettes)</div>
                  <div className="theme-gallery">
                    {THEME_LIST.map((t) => {
                      const selected = t.id === theme;
                      const dotColor = t.isLight ? activeAccentMeta.lightHex : activeAccentMeta.darkHex;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          className={`theme-card${selected ? ' active' : ''}`}
                          onClick={() => setTheme(t.id as ThemeId)}
                        >
                          <div className="theme-preview">
                            <div
                              className="theme-preview-bar"
                              style={{ background: t.swatchApp }}
                            >
                              <span className="theme-preview-dot" style={{ background: dotColor }} />
                              <span className="theme-preview-dot" style={{ background: t.swatchText }} />
                            </div>
                            <div className="theme-preview-main">
                              <div
                                className="theme-preview-side"
                                style={{ background: t.swatchPanel }}
                              >
                                <div className="theme-preview-line" style={{ background: t.swatchText }} />
                                <div className="theme-preview-line" style={{ background: dotColor, opacity: 0.9 }} />
                                <div className="theme-preview-line" style={{ background: t.swatchText }} />
                              </div>
                              <div
                                className="theme-preview-vp"
                                style={{
                                  background: `linear-gradient(180deg, ${rgbCss(t.bgTop)}, ${rgbCss(t.bgBottom)})`,
                                }}
                              >
                                <span
                                  className="theme-preview-orb"
                                  style={{ background: dotColor }}
                                />
                              </div>
                            </div>
                          </div>
                          <div className="theme-card-meta">
                            <div>
                              <div className="theme-card-name">{t.name}</div>
                              <div className="theme-card-desc">{t.description}</div>
                            </div>
                            {selected && (
                              <span className="theme-check-pill">
                                <Check size={10} />
                              </span>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="settings-group">
                  <div className="settings-group-title">Accent Color</div>
                  <div className="accent-swatch-grid">
                    {ACCENT_LIST.map((a) => {
                      const hex = light ? a.lightHex : a.darkHex;
                      return (
                        <button
                          key={a.id}
                          type="button"
                          className={`accent-swatch-btn${accent === a.id ? ' active' : ''}`}
                          title={a.description}
                          onClick={() => setAccent(a.id as AccentId)}
                        >
                          <span className="accent-swatch-dot" style={{ background: hex }} />
                          <span>{a.name}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="settings-group">
                  <div className="settings-group-title">Interface Density</div>
                  <SegmentedControl
                    accentActive
                    value={density}
                    options={[
                      { value: 'comfortable', label: 'Comfortable (28 px)' },
                      { value: 'compact', label: 'Compact (24 px)' },
                    ]}
                    onChange={setDensity}
                  />
                </div>

                <div className="settings-group">
                  <div className="settings-group-title">3D Viewport Background</div>
                  <div className="vp-bg-cards">
                    {VIEWPORT_BG_LIST.map((bg) => {
                      const top = bg.id === 'match-theme' ? rgbCss(activeThemeMeta.bgTop) : bg.cssTop;
                      const bot = bg.id === 'match-theme' ? rgbCss(activeThemeMeta.bgBottom) : bg.cssBottom;
                      return (
                        <button
                          key={bg.id}
                          type="button"
                          className={`vp-bg-card${viewportBgPreset === bg.id ? ' active' : ''}`}
                          title={bg.description}
                          onClick={() => setViewportBgPreset(bg.id as ViewportBgPreset)}
                        >
                          <span
                            className="vp-bg-card-swatch"
                            style={{ background: `linear-gradient(180deg, ${top}, ${bot})` }}
                          />
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-primary)' }}>
                              {bg.name}
                            </div>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="settings-group">
                  <div className="settings-group-title">HUD &amp; Startup</div>
                  <div className="section-card" style={{ marginBottom: 0 }}>
                    <ToggleSwitch
                      label="Show Telemetry Pill"
                      description="Compact FPS, rendered point count & VRAM pill in the viewport"
                      checked={showTelemetryHud}
                      onChange={setShowTelemetryHud}
                    />
                    <ToggleSwitch
                      label="Show Navigation Hint"
                      description="Subtle orbit/pan/fly hint that auto-fades after your first drag"
                      checked={showControlsHint}
                      onChange={setShowControlsHint}
                    />
                    <ToggleSwitch
                      label="Load 1M Sample Cloud on Startup"
                      description="Skip the Welcome Overlay and auto-generate a demo terrain scene"
                      checked={loadSampleOnStartup}
                      onChange={setLoadSampleOnStartup}
                    />
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                  <button type="button" className="ui-btn sm" onClick={resetUiPrefs}>
                    <RotateCcw size={12} />
                    <span>Reset Appearance Defaults</span>
                  </button>
                </div>
              </>
            )}

            {tab === 'rendering' && (
              <>
                <div className="settings-group">
                  <div className="settings-group-title">3D Point Cloud Rasterizer</div>
                  <div className="section-card" style={{ marginBottom: 0 }}>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span className="ui-slider-label">Graphics Backend</span>
                      <SegmentedControl
                        fullWidth
                        accentActive
                        value={preferredBackend === 'webgl2' ? 'webgl2' : 'webgpu'}
                        options={[
                          { value: 'webgpu', label: 'Auto (WebGPU Compute)' },
                          { value: 'webgl2', label: 'WebGL 2 Compatibility' },
                        ]}
                        onChange={(next) => {
                          setPreferredBackend(next);
                          updateRenderSettings({
                            rasterizerMode: next === 'webgl2' ? 'webgl2' : 'webgpu-hqs',
                          });
                          requestViewportRemount();
                        }}
                      />
                    </div>

                    {preferredBackend !== 'webgl2' && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                        <span className="ui-slider-label">WebGPU Splat Mode</span>
                        <SegmentedControl
                          fullWidth
                          accentActive
                          value={renderSettings.rasterizerMode === 'webgpu-fast' ? 'webgpu-fast' : 'webgpu-hqs'}
                          options={[
                            { value: 'webgpu-hqs', label: 'HQS Anti-Aliased Splatting' },
                            { value: 'webgpu-fast', label: 'Fast Single-Pass Atomic' },
                          ]}
                          onChange={(rasterizerMode) => updateRenderSettings({ rasterizerMode })}
                        />
                      </div>
                    )}

                    <SliderField
                      label="LOD Point Budget"
                      value={renderSettings.pointBudget}
                      min={1_000_000}
                      max={25_000_000}
                      step={1_000_000}
                      formatValue={(v) => `${(v / 1e6).toFixed(0)}M points`}
                      onChange={(pointBudget) => updateRenderSettings({ pointBudget })}
                    />

                    <SliderField
                      label="Default Point Size"
                      value={renderSettings.pointSize}
                      min={1}
                      max={5}
                      step={1}
                      unit="px"
                      onChange={(pointSize) => updateRenderSettings({ pointSize })}
                    />

                    <ToggleSwitch
                      label="Eye-Dome Lighting (EDL)"
                      description="Real-time depth silhouette shading"
                      checked={renderSettings.edlEnabled}
                      onChange={(edlEnabled) => updateRenderSettings({ edlEnabled })}
                    />

                    {renderSettings.edlEnabled && (
                      <SliderField
                        label="EDL Strength"
                        value={renderSettings.edlStrength}
                        min={0.1}
                        max={3.0}
                        step={0.1}
                        precision={1}
                        onChange={(edlStrength) => updateRenderSettings({ edlStrength })}
                      />
                    )}
                  </div>
                </div>

                <div className="settings-group">
                  <div className="settings-group-title">Detected Hardware</div>
                  <div className="section-card" style={{ marginBottom: 0 }}>
                    <div className="kv-grid">
                      <span className="kv-key">GPU Adapter</span>
                      <span className="kv-val mono">{gpuInfo?.description ?? 'Detecting…'}</span>
                      <span className="kv-key">Active Backend</span>
                      <span className="kv-val mono" style={{ color: activeAccentHex }}>
                        {stats ? stats.rasterizerMode.toUpperCase() : gpuInfo?.backend.toUpperCase() ?? '…'}
                      </span>
                      <span className="kv-key">CPU</span>
                      <span className="kv-val mono">{sysInfo?.cpuBrand ?? '…'}</span>
                      <span className="kv-key">SIMD Dispatch</span>
                      <span className="kv-val mono">
                        {sysInfo ? `${sysInfo.logicalCores}T · ${sysInfo.simdLevel} (${sysInfo.mortonKernel})` : '…'}
                      </span>
                      <span className="kv-key">Native Engine</span>
                      <span className="kv-val mono">
                        {sysInfo ? `v${sysInfo.addonVersion} (${sysInfo.crtStatic ? 'static CRT' : 'dynamic'})` : '…'}
                      </span>
                    </div>
                  </div>
                </div>
              </>
            )}

            {tab === 'memory' && (
              <>
                <div className="settings-group">
                  <div className="settings-group-title">Memory &amp; Budgets</div>
                  <div className="section-card" style={{ marginBottom: 0 }}>
                    <div className="kv-grid">
                      <span className="kv-key">Host RAM</span>
                      <span className="kv-val mono">
                        {sysInfo ? fmtBytes(sysInfo.totalRamBytes) : '—'}
                      </span>
                      <span className="kv-key">GPU Tile VRAM</span>
                      <span className="kv-val mono">
                        {stats ? `${fmtBytes(stats.vramUsedBytes)} / ${fmtBytes(stats.vramBudgetBytes)}` : '—'}
                      </span>
                      <span className="kv-key">Recent Files</span>
                      <span className="kv-val mono">{recentCount} saved</span>
                    </div>

                    <div style={{ display: 'flex', gap: 8, marginTop: 4 }}>
                      <button
                        type="button"
                        className="ui-btn sm"
                        disabled={recentCount === 0}
                        onClick={() => {
                          void window.cnori.clearRecentFiles();
                          setRecentCount(0);
                        }}
                      >
                        <Trash2 size={12} />
                        <span>Clear Recent Files</span>
                      </button>

                      <button
                        type="button"
                        className="ui-btn sm"
                        onClick={() => {
                          onResetLayout();
                          setOpen(false);
                        }}
                      >
                        <LayoutGrid size={12} />
                        <span>Reset Workspace Layout</span>
                      </button>
                    </div>
                  </div>
                </div>
              </>
            )}

            {tab === 'shortcuts' && (
              <div className="settings-group">
                <div className="settings-group-title">Keyboard Shortcuts</div>
                <input
                  type="text"
                  className="search-input"
                  placeholder="Search shortcuts (e.g. zen, camera, undo, gizmo)…"
                  value={shortcutFilter}
                  onChange={(e) => setShortcutFilter(e.target.value)}
                />
                <div className="shortcuts-grid">
                  {filteredShortcuts.map((item) => (
                    <div key={`${item.cat}-${item.label}`} className="shortcut-row">
                      <span>{item.label}</span>
                      <span className="ui-kbd">{item.keys}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
