/**
 * Phase 8.7: the views of a flythrough video, how it is exported, and where the preview is.
 *
 * Views are part of the scene: they are undone with Ctrl+Z, saved in the project and cleared with a
 * new scene. The export settings are kept for the session.
 */
import { create } from 'zustand';
import {
  buildCameraPath,
  MAX_GAP_SECONDS,
  MIN_GAP_SECONDS,
  type CameraPath,
  type CameraView,
  type Vec3,
} from '@engine/film/cameraPath';
import { MAX_FILM_FRAMES, type FilmFormat } from '@shared/film';
import { useHistoryStore } from '@ui/stores/historyStore';

export interface FlythroughView {
  id: string;
  /** In the scene frame whose absolute origin was `origin` (BL-074). */
  camera: CameraView;
  origin: Vec3 | null;
  /** Key of its small picture in `pictures`. */
  picture: string;
}

export const FILM_HEIGHTS = [720, 1080, 2160] as const;
export type FilmHeight = (typeof FILM_HEIGHTS)[number];

export interface FilmOptions {
  format: FilmFormat;
  height: FilmHeight;
  fps: 30 | 60;
  showTriad: boolean;
  showColorBar: boolean;
}

export const MAX_FLYTHROUGH_VIEWS = 100;
export const DEFAULT_GAP_SECONDS = 3;

/** The trip itself: what undo restores and a project keeps. */
export interface Trip {
  views: readonly FlythroughView[];
  /** Seconds from view i to view i + 1; one fewer than there are views. */
  gaps: readonly number[];
  /** Start and stop slowly. */
  gentle: boolean;
}

export interface FlythroughState extends Trip {
  pictures: Readonly<Record<string, string>>;
  options: FilmOptions;
  playing: boolean;
  /** Where the preview is, in seconds. */
  position: number;
  /** An export is running (or asking where to save). */
  exporting: boolean;
  /** The export in the job list. */
  jobId: string | null;

  /** Changes the trip as one undo step. */
  edit: (label: string, change: Partial<Trip>) => void;
  setPicture: (key: string, dataUrl: string) => void;
  setOptions: (change: Partial<FilmOptions>) => void;
  /** Puts back the trip of a project; not an undo step. */
  restore: (trip: Trip, pictures: Readonly<Record<string, string>>) => void;
  reset: () => void;
}

let nextId = 1;
export const newViewId = (): string => `view-${nextId++}`;
export const newPictureKey = (): string => `pic-${nextId++}`;

const EMPTY: Trip & Pick<FlythroughState, 'pictures' | 'playing' | 'position'> = {
  views: [],
  gaps: [],
  gentle: true,
  pictures: {},
  playing: false,
  position: 0,
};

export const clampGap = (s: number): number =>
  Math.round(Math.min(MAX_GAP_SECONDS, Math.max(MIN_GAP_SECONDS, Number.isFinite(s) ? s : DEFAULT_GAP_SECONDS)) * 100) / 100;

/** One gap between every two views, whatever was given. */
export function fitGaps(gaps: readonly number[], viewCount: number): number[] {
  return Array.from({ length: Math.max(0, viewCount - 1) }, (_, i) => clampGap(gaps[i] ?? DEFAULT_GAP_SECONDS));
}

export const useFlythroughStore = create<FlythroughState>((set, get) => ({
  ...EMPTY,
  options: { format: 'webm', height: 1080, fps: 30, showTriad: false, showColorBar: false },
  exporting: false,
  jobId: null,

  edit: (label, change) => {
    const { views, gaps, gentle } = get();
    const before: Trip = { views, gaps, gentle };
    const next = { ...before, ...change };
    const after: Trip = { ...next, gaps: fitGaps(next.gaps, next.views.length) };
    useHistoryStore.getState().executeCommand({
      label,
      execute: () => set({ ...after }),
      undo: () => set({ ...before }),
    });
  },
  setPicture: (key, dataUrl) => set((s) => ({ pictures: { ...s.pictures, [key]: dataUrl } })),
  setOptions: (change) => set((s) => ({ options: { ...s.options, ...change } })),
  restore: (trip, pictures) =>
    set({ ...EMPTY, ...trip, gaps: fitGaps(trip.gaps, trip.views.length), pictures }),
  reset: () => set({ ...EMPTY }),
}));

/** A view's camera in the scene frame of today: the scene's origin can change after it was added. */
export function cameraInFrame(v: FlythroughView, sceneOrigin: readonly number[] | null): CameraView {
  const at = (o: readonly number[] | null, k: number): number => o?.[k] ?? 0;
  return {
    ...v.camera,
    target: [0, 1, 2].map((k) => v.camera.target[k] + at(v.origin, k) - at(sceneOrigin, k)) as Vec3,
  };
}

let memo: { trip: Trip; origin: readonly number[] | null; path: CameraPath | null } | null = null;

/** The camera path of the trip; null without views. The same trip gives the same object. */
export function flythroughPath(trip: Trip, sceneOrigin: readonly number[] | null): CameraPath | null {
  if (
    memo &&
    memo.trip.views === trip.views &&
    memo.trip.gaps === trip.gaps &&
    memo.trip.gentle === trip.gentle &&
    memo.origin === sceneOrigin
  ) {
    return memo.path;
  }
  const path =
    trip.views.length === 0
      ? null
      : buildCameraPath(
          trip.views.map((v, i) => ({ view: cameraInFrame(v, sceneOrigin), seconds: trip.gaps[i] ?? 0 })),
          trip.gentle
        );
  memo = { trip: { views: trip.views, gaps: trip.gaps, gentle: trip.gentle }, origin: sceneOrigin, path };
  return path;
}

export const tripSeconds = (gaps: readonly number[]): number => gaps.reduce((a, b) => a + b, 0);

/** Frames of a video of this length. The last one is just before the end, so a circle repeats smoothly. */
export const filmFrameCount = (seconds: number, fps: number): number => Math.max(1, Math.round(seconds * fps));

export const filmWidth = (height: number): number => (height * 16) / 9;

/** Why there is nothing to play or export yet ('' = there is). */
export function flythroughBlockReason(
  s: Pick<FlythroughState, 'views' | 'gaps' | 'options'>,
  sceneIsEmpty: boolean
): string {
  if (sceneIsEmpty) return 'Open a file first.';
  if (s.views.length === 0) return 'Add at least two views first.';
  if (s.views.length === 1) return 'Move the camera and add one more view.';
  if (filmFrameCount(tripSeconds(s.gaps), s.options.fps) > MAX_FILM_FRAMES) {
    return `A video can be at most ${MAX_FILM_FRAMES / s.options.fps / 60} minutes long at ${s.options.fps} frames per second.`;
  }
  return '';
}
