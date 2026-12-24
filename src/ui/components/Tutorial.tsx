import React, { useEffect, useRef, useState } from 'react';
import { generateSyntheticAction } from '@ui/actions/workspaceActions';
import { useSceneStore } from '@ui/stores/sceneStore';
import { endTutorial, hideTip, moveTutorial, TUTORIAL_STEPS, useTutorialStore } from '@ui/stores/tutorialStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { Callout } from './ui/Callout';

export const TIP_DURATION_MS = 15_000;

const TutorialCard: React.FC<{ index: number }> = ({ index }) => {
  const step = TUTORIAL_STEPS[index];
  const last = index === TUTORIAL_STEPS.length - 1;
  const count = useSceneStore((s) => Object.keys(s.entities).length);

  // Opening a file is the first step: once one is there, the next one follows by itself.
  const before = useRef(count);
  useEffect(() => {
    if (step.id === 'open' && count > before.current) moveTutorial(1);
    before.current = count;
  }, [count, step.id]);

  return (
    <Callout anchor={step.anchor} side={step.side} title={step.title} onClose={endTutorial} closeLabel="Close the tutorial">
      <p className="callout-text" aria-live="polite">
        {step.text}
      </p>
      <div className="callout-foot">
        <span className="callout-count">
          {index + 1} of {TUTORIAL_STEPS.length}
        </span>
        {!last && (
          <button type="button" className="ui-btn ghost sm" onClick={endTutorial}>
            Skip
          </button>
        )}
        {index > 0 && (
          <button type="button" className="ui-btn sm" onClick={() => moveTutorial(-1)}>
            Back
          </button>
        )}
        {step.id === 'open' && count === 0 && (
          <button
            type="button"
            className="ui-btn sm"
            onClick={() => {
              void generateSyntheticAction(1_000_000);
              moveTutorial(1);
            }}
          >
            Use a Sample
          </button>
        )}
        <button type="button" className="ui-btn primary sm" onClick={() => moveTutorial(1)}>
          {last ? 'Done' : 'Next'}
        </button>
      </div>
    </Callout>
  );
};

/** Points once at the Pipeline button; using any button, the time or the X takes it away. */
const PipelineTip: React.FC = () => {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    if (held) return;
    const timer = window.setTimeout(hideTip, TIP_DURATION_MS);
    return () => window.clearTimeout(timer);
  }, [held]);
  // Someone who goes on with another tool does not need it, and it would cover that tool's panel.
  useEffect(() => {
    const onPointerDown = (e: PointerEvent): void => {
      const el = e.target as Element | null;
      if (el?.closest('button, [role="menuitem"], .dv-tab') && !el.closest('.callout')) hideTip();
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => window.removeEventListener('pointerdown', onPointerDown, true);
  }, []);
  return (
    <Callout anchor="pipeline" side="below" title="Just say what you want" onClose={hideTip} closeLabel="Close the tip" onHover={setHeld}>
      <p className="callout-text" role="status">
        Press Pipeline and type it in your own words.
      </p>
    </Callout>
  );
};

export const TutorialLayer: React.FC = () => {
  const step = useTutorialStore((s) => s.step);
  const tip = useTutorialStore((s) => s.tip);
  // Out of the way of dialogs and of the full-window 3D view; it comes back after them.
  const covered = useSceneStore((s) => s.commandPaletteOpen || s.transformModalOpen);
  const away = useUiPrefsStore((s) => s.helpOpen || s.settingsOpen || s.zenMode);
  if (covered || away) return null;
  if (step !== null) return <TutorialCard index={step} />;
  return tip ? <PipelineTip /> : null;
};
