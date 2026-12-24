/** Phase 8.7: the Video panel: the views the camera visits, a preview, and the export. */
import React, { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Camera, Film, Images, Play, Plus, RefreshCw, RotateCw, Square, X } from 'lucide-react';
import { MAX_GAP_SECONDS, MIN_GAP_SECONDS } from '@engine/film/cameraPath';
import { videoBitrate } from '@engine/film/videoFrameEncoder';
import type { FilmFormat } from '@shared/film';
import {
  addViewAction,
  exportFlythroughAction,
  goToViewAction,
  moveViewAction,
  playPreviewAction,
  removeViewAction,
  replaceViewAction,
  seekPreviewAction,
  setGapAction,
  setGentleAction,
  setTripSecondsAction,
  stopPreviewAction,
  turnAroundAction,
} from '@ui/actions/flythroughActions';
import { shownColorBar } from '@ui/actions/workspaceActions';
import {
  FILM_HEIGHTS,
  filmFrameCount,
  filmWidth,
  flythroughBlockReason,
  flythroughPath,
  tripSeconds,
  useFlythroughStore,
  type FilmHeight,
  type FlythroughView,
} from '@ui/stores/flythroughStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { SegmentedControl, ToggleSwitch, rangeFill } from '@ui/components/ui';
import { RunHint } from '@ui/components/ui/RunHint';

const FORMATS: ReadonlyArray<{ value: FilmFormat; label: string; title: string }> = [
  { value: 'webm', label: 'Video', title: 'One WebM file. It plays in browsers and VLC' },
  { value: 'png', label: 'Images', title: 'A new folder of numbered PNG images, for a video editor' },
];
const SIZE_LABEL: Record<FilmHeight, string> = { 720: '720p', 1080: '1080p', 2160: '4K' };
const SIZES = FILM_HEIGHTS.map((h) => ({ value: String(h), label: SIZE_LABEL[h], title: `${filmWidth(h)} x ${h} pixels` }));
const RATES = [
  { value: '30', label: '30', title: '30 frames per second' },
  { value: '60', label: '60', title: '60 frames per second: smoother, and twice the work' },
];

const sizeText = (bytes: number): string => {
  const mb = bytes / 1e6;
  return mb < 10 ? `${mb.toFixed(1)} MB` : mb < 1000 ? `${Math.round(mb)} MB` : `${(mb / 1000).toFixed(1)} GB`;
};
const secondsText = (s: number): string => `${s.toFixed(1)} s`;

/** A number that is applied when the field is left or Enter is pressed: each change is one undo step. */
const SecondsField: React.FC<{
  id: string;
  label: string;
  value: number;
  max: number;
  onCommit: (v: number) => void;
}> = ({ id, label, value, max, onCommit }) => {
  const [draft, setDraft] = useState<string | null>(null);
  const v = Number(draft);
  const bad = draft !== null && (draft.trim() === '' || !(v >= MIN_GAP_SECONDS && v <= max));
  const commit = (): void => {
    if (draft !== null && !bad) onCommit(v);
    setDraft(null);
  };
  return (
    <input
      id={id}
      className="num-input"
      type="number"
      aria-label={label}
      aria-invalid={bad}
      title={bad ? `A number from ${MIN_GAP_SECONDS} to ${Math.round(max)}` : label}
      min={MIN_GAP_SECONDS}
      max={max}
      step={0.5}
      value={draft ?? String(Math.round(value * 100) / 100)}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit();
        if (e.key === 'Escape') setDraft(null);
      }}
    />
  );
};

const ViewRow: React.FC<{
  view: FlythroughView;
  index: number;
  count: number;
  gap: number | undefined;
  picture: string | undefined;
  current: boolean;
}> = ({ view, index, count, gap, picture, current }) => {
  const n = index + 1;
  return (
    <li className="film-view">
      <div className={`film-card${current ? ' is-current' : ''}`}>
        <button
          type="button"
          className="film-picture"
          aria-current={current}
          title={`Go to view ${n}`}
          aria-label={`Go to view ${n}`}
          onClick={() => goToViewAction(view.id)}
        >
          {picture ? <img src={picture} alt="" draggable={false} /> : <Camera size={16} />}
          <span className="film-number">{n}</span>
        </button>
        <div className="film-actions">
          <button type="button" className="mini-btn" title="Replace it with what the 3D view shows now" onClick={() => replaceViewAction(view.id)}>
            <RefreshCw size={13} />
            <span>Replace</span>
          </button>
          <div className="film-small-actions">
            <button type="button" className="mini-btn" title="Visit it earlier" aria-label={`Move view ${n} up`} disabled={index === 0} onClick={() => moveViewAction(view.id, -1)}>
              <ArrowUp size={13} />
            </button>
            <button type="button" className="mini-btn" title="Visit it later" aria-label={`Move view ${n} down`} disabled={index === count - 1} onClick={() => moveViewAction(view.id, 1)}>
              <ArrowDown size={13} />
            </button>
            <button type="button" className="mini-btn danger" title="Remove this view" aria-label={`Remove view ${n}`} onClick={() => removeViewAction(view.id)}>
              <X size={13} />
            </button>
          </div>
        </div>
      </div>
      {gap !== undefined && (
        <div className="film-gap">
          <SecondsField
            id={`${view.id}-gap`}
            label={`Seconds from view ${n} to view ${n + 1}`}
            value={gap}
            max={MAX_GAP_SECONDS}
            onCommit={(v) => setGapAction(index, v)}
          />
          <span aria-hidden="true">seconds</span>
        </div>
      )}
    </li>
  );
};

/** Its own component: the position changes with every frame of the preview. */
const Preview: React.FC<{ duration: number; disabled: boolean; reason: string }> = ({ duration, disabled, reason }) => {
  const playing = useFlythroughStore((s) => s.playing);
  const position = Math.min(duration, useFlythroughStore((s) => s.position));
  return (
    <div className="film-preview">
      <button
        type="button"
        className="mini-btn"
        disabled={disabled}
        title={playing ? 'Stop (Esc)' : reason || 'Show the trip in the 3D view'}
        onClick={playing ? stopPreviewAction : playPreviewAction}
      >
        {playing ? <Square size={13} /> : <Play size={13} />}
        <span>{playing ? 'Stop' : 'Play'}</span>
      </button>
      <input
        type="range"
        aria-label="Position in the video"
        aria-valuetext={secondsText(position)}
        min={0}
        max={Math.max(duration, 0.01)}
        step={0.01}
        value={position}
        disabled={disabled}
        style={rangeFill(position, 0, Math.max(duration, 0.01))}
        onChange={(e) => seekPreviewAction(Number(e.target.value))}
      />
      <span className="film-time">{secondsText(position)}</span>
    </div>
  );
};

/** The view the preview stands on, as an index; -1 between views. */
function useCurrentView(times: readonly number[]): number {
  return useFlythroughStore((s) => (s.playing ? -1 : times.findIndex((t) => Math.abs(t - s.position) < 0.005)));
}

export const FlythroughPanel: React.FC = () => {
  const views = useFlythroughStore((s) => s.views);
  const gaps = useFlythroughStore((s) => s.gaps);
  const gentle = useFlythroughStore((s) => s.gentle);
  const pictures = useFlythroughStore((s) => s.pictures);
  const options = useFlythroughStore((s) => s.options);
  const exporting = useFlythroughStore((s) => s.exporting);
  const jobId = useFlythroughStore((s) => s.jobId);
  const setOptions = useFlythroughStore((s) => s.setOptions);
  const cancelling = useJobStore((s) => s.jobs.some((j) => j.id === jobId && j.status === 'cancelling'));
  const sceneOrigin = useSceneStore((s) => s.sceneOrigin);
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);

  const path = useMemo(() => flythroughPath({ views, gaps, gentle }, sceneOrigin), [views, gaps, gentle, sceneOrigin]);
  const current = useCurrentView(path?.times ?? []);
  const isEmpty = Object.keys(entities).length === 0;
  const blocked = flythroughBlockReason({ views, gaps, options }, isEmpty);
  const hasScale = useMemo(() => shownColorBar() !== null, [entities, selectedIds]);
  const mixed = views.some((v) => v.camera.projection !== views[0].camera.projection);

  const seconds = tripSeconds(gaps);
  const { height, fps, format } = options;
  const frames = filmFrameCount(seconds, fps);
  // Upper ends from real scans: scattered points take up to 2.4 times the bitrate asked for, and
  // images up to 1.2 bytes per pixel.
  const bytes =
    format === 'webm'
      ? (videoBitrate({ width: filmWidth(height), height, fps }) * seconds * 2.5) / 8
      : frames * filmWidth(height) * height * 1.5;

  return (
    <div className="panel-body film-panel">
      <fieldset className="pipe-scroll" disabled={exporting}>
        <section className="section-card">
          <div className="section-title">Views</div>
          {views.length === 0 && (
            <p className="pipe-note">
              The camera flies smoothly from one view to the next. Turn the 3D view to where the video should start and add it, then do
              the same for each place it should visit.
            </p>
          )}
          {views.length > 0 && (
            <ol className="film-views">
              {views.map((v, i) => (
                <ViewRow key={v.id} view={v} index={i} count={views.length} gap={gaps[i]} picture={pictures[v.picture]} current={i === current} />
              ))}
            </ol>
          )}
          <div className="film-add">
            <button type="button" className="mini-btn accent" disabled={isEmpty} title="Add what the 3D view shows now" onClick={addViewAction}>
              <Plus size={13} />
              <span>Add This View</span>
            </button>
            <button
              type="button"
              className="mini-btn"
              disabled={isEmpty}
              title={`A full circle around the middle of the 3D view${views.length > 0 ? '. It replaces the views above' : ''}`}
              onClick={turnAroundAction}
            >
              <RotateCw size={13} />
              <span>Turn Around the Scene</span>
            </button>
          </div>
          {isEmpty && <RunHint reason="Open a file first." />}
          {views.length === 1 && !isEmpty && <RunHint reason={blocked} />}
        </section>

        {views.length > 1 && (
          <section className="section-card">
            <div className="section-title">Preview</div>
            <Preview duration={path?.duration ?? 0} disabled={blocked !== ''} reason={blocked} />
            <div className="ctrl-row">
              <label htmlFor="film-length" title="Changes all the times between the views together">
                Length (seconds)
              </label>
              <SecondsField
                id="film-length"
                label="Length of the whole video in seconds"
                value={seconds}
                max={MAX_GAP_SECONDS * gaps.length}
                onCommit={setTripSecondsAction}
              />
            </div>
            <ToggleSwitch
              label="Start and stop slowly"
              description="Turn off for a video that repeats"
              checked={gentle}
              disabled={exporting}
              onChange={setGentleAction}
            />
            {mixed && (
              <p className="pipe-note">
                Some views are perspective and some orthographic. The video is {views[0].camera.projection} throughout, like view 1.
              </p>
            )}
          </section>
        )}

        {views.length > 1 && (
          <section className="section-card">
            <div className="section-title">Save As</div>
            <SegmentedControl fullWidth ariaLabel="Save as" options={FORMATS} value={format} onChange={(v) => setOptions({ format: v })} />
            <p className="pipe-note film-format-note">{FORMATS.find((f) => f.value === format)?.title}.</p>
            <div className="ctrl-row">
              <span>Size</span>
              <SegmentedControl ariaLabel="Size" options={SIZES} value={String(height)} onChange={(v) => setOptions({ height: Number(v) as FilmHeight })} />
            </div>
            <div className="ctrl-row">
              <span>Frames per second</span>
              <SegmentedControl ariaLabel="Frames per second" options={RATES} value={String(fps)} onChange={(v) => setOptions({ fps: Number(v) as 30 | 60 })} />
            </div>
            <ToggleSwitch label="Show the X, Y, Z axes" checked={options.showTriad} disabled={exporting} onChange={(v) => setOptions({ showTriad: v })} />
            <ToggleSwitch
              label="Show the colour scale"
              description={hasScale ? undefined : 'Select a cloud coloured by height or a field'}
              checked={options.showColorBar && hasScale}
              disabled={exporting || !hasScale}
              onChange={(v) => setOptions({ showColorBar: v })}
            />
          </section>
        )}
      </fieldset>

      {(views.length > 1 || exporting) && (
        <div className="pipe-foot">
          {exporting ? (
            <button
              type="button"
              className="btn-primary"
              disabled={jobId === null || cancelling}
              onClick={() => jobId && useJobStore.getState().cancelJob(jobId)}
            >
              <Square size={13} />
              <span>{cancelling ? 'Stopping…' : 'Stop the Export'}</span>
            </button>
          ) : (
            <button type="button" className="btn-primary" disabled={blocked !== ''} title={blocked} onClick={() => void exportFlythroughAction()}>
              {format === 'webm' ? <Film size={13} /> : <Images size={13} />}
              <span>{format === 'webm' ? 'Export Video…' : 'Export Images…'}</span>
            </button>
          )}
          {!exporting && blocked === '' && (
            <div className="run-hint film-estimate">
              {frames} {format === 'webm' ? 'frames' : 'images'}, up to about {sizeText(bytes)}
            </div>
          )}
          {!exporting && <RunHint reason={blocked} />}
        </div>
      )}
    </div>
  );
};
