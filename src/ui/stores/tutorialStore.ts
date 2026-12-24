/**
 * 12.2: the tutorial for people who open the app for the first time, and the one-time tip about the
 * Pipeline. Both are a small card that points at the real part of the window (components/Tutorial.tsx)
 * and never block it.
 */
import { create } from 'zustand';
import type { CalloutSide } from '@ui/components/ui/placeCallout';
import { useSceneStore } from './sceneStore';
import { useUiPrefsStore } from './uiPrefsStore';

export interface TutorialStep {
  id: 'open' | 'view' | 'tree' | 'tools' | 'help';
  title: string;
  text: string;
  /** `data-guide` of the part of the window it points at. */
  anchor: string;
  side: CalloutSide;
}

export const TUTORIAL_STEPS: readonly TutorialStep[] = [
  {
    id: 'open',
    title: 'Open a file',
    text: 'Drop it anywhere in the window, or press Open.',
    anchor: 'open',
    side: 'below',
  },
  {
    id: 'view',
    title: 'Move around',
    text: 'Drag to turn, drag with the right button to move, scroll to zoom. Press F if you get lost.',
    anchor: 'view',
    side: 'inside',
  },
  {
    id: 'tree',
    title: 'Your files',
    text: 'Everything you open is listed here. Click an item to select it: tools work on what is selected. The eye hides it.',
    anchor: 'tree',
    side: 'right',
  },
  {
    id: 'tools',
    title: 'Tools',
    text: 'Point at a button up here to see what it does. Or press Pipeline and say what you want in your own words.',
    anchor: 'pipeline',
    side: 'below',
  },
  {
    id: 'help',
    title: 'Safe to try',
    text: 'Ctrl+Z undoes the last step, and your own file changes only if you save over it. Help is here, or press F1.',
    anchor: 'help',
    side: 'below',
  },
];

interface TutorialState {
  /** The step on screen, or null when the tutorial is not running. */
  step: number | null;
  /** The one-time tip that points at the Pipeline button. */
  tip: boolean;
}

export const useTutorialStore = create<TutorialState>(() => ({ step: null, tip: false }));

/** Starts it, from the first step. From then on it only comes back when asked for. */
export function startTutorial(): void {
  const prefs = useUiPrefsStore.getState();
  prefs.setHelpOpen(false);
  prefs.setSettingsOpen(false);
  prefs.setZenMode(false);
  prefs.setTutorialSeen(true);
  useTutorialStore.setState({ step: 0, tip: false });
}

/** Skipped or done. The Pipeline tip would only repeat a step, so it is not shown any more. */
export function endTutorial(): void {
  useUiPrefsStore.getState().setDescribeTipSeen();
  useTutorialStore.setState({ step: null });
}

/** `by` 1 = Next (Done on the last step), -1 = Back. */
export function moveTutorial(by: 1 | -1): void {
  const { step } = useTutorialStore.getState();
  if (step === null) return;
  const to = Math.max(0, step + by);
  if (to >= TUTORIAL_STEPS.length) endTutorial();
  else useTutorialStore.setState({ step: to });
}

/**
 * Start-up: shows the tutorial by itself once, to someone new, when no file is being opened.
 * Never called in smoke, benchmark and stress runs.
 */
export function offerTutorial(openingFiles: boolean): void {
  const prefs = useUiPrefsStore.getState();
  if (prefs.tutorialSeen) return;
  if (openingFiles || Object.keys(useSceneStore.getState().entities).length > 0) {
    prefs.setTutorialSeen(false); // writes it down: still new here at the next start
    return;
  }
  startTutorial();
}

export const hideTip = (): void => useTutorialStore.setState({ tip: false });
