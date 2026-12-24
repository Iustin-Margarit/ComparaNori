import React, { useEffect, useRef } from 'react';
import { useSceneStore } from '@ui/stores/sceneStore';
import {
  THEME_BY_ID,
  VIEWPORT_BG_LIST,
  useUiPrefsStore,
  type ViewportBgPreset,
} from '@ui/stores/uiPrefsStore';
import { SegmentedControl, SliderField, ToggleSwitch } from '@ui/components/ui';
import { toggleDistinctCloudColorsAction } from '@ui/actions/workspaceActions';

export interface DisplayPopoverProps {
  onClose: () => void;
}

export const DisplayPopover: React.FC<DisplayPopoverProps> = ({ onClose }) => {
  const renderSettings = useSceneStore((s) => s.renderSettings);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);
  const gpuInfo = useSceneStore((s) => s.gpuInfo);

  const theme = useUiPrefsStore((s) => s.theme);
  const viewportBgPreset = useUiPrefsStore((s) => s.viewportBgPreset);
  const setViewportBgPreset = useUiPrefsStore((s) => s.setViewportBgPreset);
  const showTelemetryHud = useUiPrefsStore((s) => s.showTelemetryHud);
  const setShowTelemetryHud = useUiPrefsStore((s) => s.setShowTelemetryHud);
  const showColorLegend = useUiPrefsStore((s) => s.showColorLegend);
  const setShowColorLegend = useUiPrefsStore((s) => s.setShowColorLegend);
  const showControlsHint = useUiPrefsStore((s) => s.showControlsHint);
  const setShowControlsHint = useUiPrefsStore((s) => s.setShowControlsHint);

  const showTargetLabels = useUiPrefsStore((s) => s.showTargetLabels);
  const setShowTargetLabels = useUiPrefsStore((s) => s.setShowTargetLabels);

  const popRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        popRef.current &&
        !popRef.current.contains(target) &&
        !target?.closest('.vp-strip-disp-trigger') &&
        !target?.closest('.vp-deck-disp-trigger') &&
        !target?.closest('.vp-quick-pill')
      ) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.preventDefault();
      onClose();
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [onClose]);

  const isWebGpu = gpuInfo?.backend === 'webgpu';
  const activeThemeMeta = THEME_BY_ID[theme];

  return (
    <div
      ref={popRef}
      className="vp-display-popover fui-reticle"
      onMouseDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      <div className="vp-display-heading">3D Viewport Display</div>

      <SliderField
        label="Point Size"
        value={renderSettings.pointSize}
        min={1}
        max={5}
        step={1}
        unit="px"
        onChange={(pointSize) => updateRenderSettings({ pointSize })}
      />

      {isWebGpu && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          <span className="ui-slider-label">WebGPU Rasterizer</span>
          <SegmentedControl
            fullWidth
            accentActive
            value={renderSettings.rasterizerMode === 'webgpu-fast' ? 'webgpu-fast' : 'webgpu-hqs'}
            options={[
              { value: 'webgpu-hqs', label: 'HQS Smooth' },
              { value: 'webgpu-fast', label: 'Fast Atomic' },
            ]}
            onChange={(mode) => updateRenderSettings({ rasterizerMode: mode })}
          />
        </div>
      )}

      <ToggleSwitch
        label="Eye-Dome Lighting (EDL)"
        description="Depth silhouette shading"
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

      <ToggleSwitch
        label="Target Labels"
        description="Marker and ID on labeled target points"
        checked={showTargetLabels}
        onChange={setShowTargetLabels}
      />

      <button
        type="button"
        className="mini-btn"
        style={{ width: '100%' }}
        title="Give each visible cloud its own solid colour (click again to restore)"
        onClick={() => toggleDistinctCloudColorsAction()}
      >
        Colour Clouds Differently
      </button>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        <span className="ui-slider-label">3D Sky Background</span>
        <div className="vp-bg-swatch-row">
          {VIEWPORT_BG_LIST.map((bg) => {
            const top = bg.id === 'match-theme' ? activeThemeMeta.swatchApp : bg.cssTop;
            const bot = bg.id === 'match-theme' ? activeThemeMeta.swatchSurface : bg.cssBottom;
            return (
              <button
                key={bg.id}
                type="button"
                className={`vp-bg-swatch${viewportBgPreset === bg.id ? ' active' : ''}`}
                title={`${bg.name} — ${bg.description}`}
                aria-label={bg.name}
                style={{ background: `linear-gradient(180deg, ${top}, ${bot})` }}
                onClick={() => setViewportBgPreset(bg.id as ViewportBgPreset)}
              />
            );
          })}
        </div>
      </div>

      <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 8, display: 'flex', flexDirection: 'column', gap: 7 }}>
        <ToggleSwitch
          label="Color Legend"
          description="Scalar / distance color bar in 3D view"
          checked={showColorLegend}
          onChange={setShowColorLegend}
        />
        <ToggleSwitch
          label="Telemetry Pill"
          checked={showTelemetryHud}
          onChange={setShowTelemetryHud}
        />
        <ToggleSwitch
          label="Navigation Hint"
          checked={showControlsHint}
          onChange={setShowControlsHint}
        />
      </div>
    </div>
  );
};
