/** Phase 8.1: the Pipeline panel: a recipe as a list of step cards, the clouds it runs on, and Run. */
import { settingUnit } from '@shared/units';
import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  FolderOpen,
  ListPlus,
  Loader2,
  Play,
  Plus,
  Ruler,
  Save,
  Sparkles,
  Square,
  X,
} from 'lucide-react';
import {
  MAX_PIPE_STEPS,
  PIPE_OPS,
  paramApplies,
  paramProblem,
  pipeOp,
  stepNeeds,
  type NumberParam,
  type ParamDef,
  type ParamValue,
  type PipeOpGroup,
  type PipeStep,
} from '@shared/pipeline/recipe';
import { RECIPE_PRESETS, presetRecipe } from '@shared/pipeline/presets';
import {
  chooseExportTargetAction,
  clearPipelineResultsAction,
  currentExportTarget,
  fieldsBefore,
  hasPipelineResults,
  loadRecipeAction,
  openPipelineAction,
  pipelineBlockReason,
  pipelineClouds,
  pipelineMeshes,
  planPipeline,
  removeStepAction,
  resolvePipelineInputs,
  runPipelineAction,
  savePipelineAction,
  type PipelineInputs,
  type StepPlan,
} from '@ui/actions/pipelineActions';
import {
  DESCRIBE_FIELD_ID,
  applyFixAction,
  askServerAction,
  buildFromTextAction,
  cancelServerAction,
  isMeasured,
  measureInputsAction,
  pipelineAdvice,
  requestScene,
} from '@ui/actions/assistantActions';
import type { Advice } from '@shared/assistant/advice';
import { MAX_REQUEST_LENGTH } from '@shared/assistant/compile';
import { exampleRequests } from '@shared/assistant/examples';
import { useAssistantStore } from '@ui/stores/assistantStore';
import { explainError } from '@ui/feedback';
import { useJobStore } from '@ui/stores/jobStore';
import { useLostItemsStore } from '@ui/stores/lostItems';
import { usePipelineStore } from '@ui/stores/pipelineStore';
import { useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { ContextMenu, ToggleSwitch, type ContextMenuEntry, type MenuTone } from '@ui/components/ui';
import { RunHint } from '@ui/components/ui/RunHint';

const GROUP_TONE: Record<PipeOpGroup, MenuTone> = {
  clean: 'process',
  compute: 'process',
  terrain: 'gis',
  compare: 'compare',
  output: 'file',
};

/** Applies valid numbers while typing; anything else is marked and dropped on leaving the field. */
const NumberField: React.FC<{ id: string; def: NumberParam; value: number; onChange: (v: number) => void }> = ({
  id,
  def,
  value,
  onChange,
}) => {
  const [draft, setDraft] = useState<string | null>(null);
  const problem = draft === null ? null : draft.trim() === '' ? `"${def.label}" is empty` : paramProblem(def, Number(draft));
  return (
    <input
      id={id}
      className="num-input"
      type="number"
      step={def.step}
      min={def.min}
      max={def.max}
      value={draft ?? value}
      aria-invalid={problem !== null}
      title={problem ?? def.title}
      onChange={(e) => {
        setDraft(e.target.value);
        const v = Number(e.target.value);
        if (e.target.value.trim() !== '' && !paramProblem(def, v)) onChange(v);
      }}
      onBlur={() => setDraft(null)}
    />
  );
};

const ParamRow: React.FC<{
  stepId: string;
  def: ParamDef;
  value: ParamValue;
  fields: () => string[];
  onChange: (v: ParamValue) => void;
}> = ({ stepId, def, value, fields, onChange }) => {
  const unit = useSceneStore((s) => s.lengthUnit);
  const id = `${stepId}-${def.id}`;
  if (def.type === 'bool') return <ToggleSwitch label={def.label} checked={value as boolean} onChange={onChange} />;
  if (def.type === 'flags') {
    const chosen = value as string[];
    return (
      <div className="feature-check-grid" role="group" aria-label={def.label}>
        {def.options.map((o) => (
          <label key={o.value} className="field-check">
            <input
              type="checkbox"
              checked={chosen.includes(o.value)}
              onChange={(e) => onChange(e.target.checked ? [...chosen, o.value] : chosen.filter((v) => v !== o.value))}
            />
            {o.label}
          </label>
        ))}
      </div>
    );
  }
  return (
    <div className="ctrl-row">
      <label htmlFor={id} title={def.title}>
        {def.label}
        {def.type === 'number' && def.unit ? ` (${settingUnit(def.unit, unit)})` : ''}
      </label>
      {def.type === 'number' ? (
        <NumberField id={id} def={def} value={value as number} onChange={onChange} />
      ) : def.type === 'select' ? (
        <select id={id} value={value as string} title={def.title} onChange={(e) => onChange(e.target.value)}>
          {def.options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      ) : (
        <>
          <input
            id={id}
            className="search-input"
            type="text"
            value={value as string}
            maxLength={def.maxLength}
            placeholder={def.placeholder}
            spellCheck={false}
            list={def.suggest ? `${id}-list` : undefined}
            onChange={(e) => onChange(e.target.value)}
          />
          {def.suggest === 'field' && (
            <datalist id={`${id}-list`}>
              {fields().map((f) => (
                <option key={f} value={f} />
              ))}
            </datalist>
          )}
        </>
      )}
    </div>
  );
};

/** What a card says under its title. */
function planText(plan: StepPlan): string {
  switch (plan.state) {
    case 'off':
      return 'Off: skipped';
    case 'running':
      return 'Working…';
    case 'waiting':
      return 'Will run';
    case 'failed':
      return explainError(plan.text).text;
    default:
      return plan.text;
  }
}

const StepMark: React.FC<{ plan: StepPlan; index: number }> = ({ plan, index }) => (
  <span className="pipe-mark" aria-hidden="true">
    {plan.state === 'ready' ? (
      <Check size={13} />
    ) : plan.state === 'running' ? (
      <Loader2 size={13} className="spin" />
    ) : plan.state === 'failed' || plan.state === 'problem' ? (
      <AlertTriangle size={13} />
    ) : (
      index + 1
    )}
  </span>
);

/** Why a setting does not fit the clouds, with the value that does. */
const AdviceRow: React.FC<{ stepId: string; advice: Advice }> = ({ stepId, advice }) => {
  const { fix } = advice;
  return (
    <div className="pipe-advice">
      <p>{advice.text}</p>
      {fix && (
        <button type="button" className="mini-btn" onClick={() => applyFixAction(stepId, fix.params)}>
          {fix.label}
        </button>
      )}
    </div>
  );
};

/** Steps from a sentence. It only fills the list below; nothing runs. */
const DescribeBox: React.FC<{ disabled: boolean; hasSteps: boolean; done: boolean }> = ({ disabled, hasSteps, done }) => {
  const { text, reply, asking, server, setText } = useAssistantStore();
  const entities = useSceneStore((s) => s.entities);
  const lostIds = useLostItemsStore((s) => s.ids);
  const examples = useMemo(() => exampleRequests(requestScene(entities)), [entities, lostIds]);
  const empty = text.trim() === '';
  const current = reply && reply.request === text.trim() ? reply : null;
  // Shown to someone who has not started yet, or whose words were not understood.
  const showExamples = !asking && (current ? current.failed : !hasSteps);
  return (
    <form
      className="pipe-ask"
      onSubmit={(e) => {
        e.preventDefault();
        void buildFromTextAction(text);
      }}
    >
      <label className="section-title" htmlFor={DESCRIBE_FIELD_ID}>
        Say What You Want
      </label>
      {!hasSteps && (
        <p className="pipe-note">
          Type it in your own words, in English or Romanian. It becomes a list of steps to check before anything runs.
        </p>
      )}
      <textarea
        id={DESCRIBE_FIELD_ID}
        className="search-input"
        placeholder="For example: remove the noise and keep only the ground"
        rows={2}
        maxLength={MAX_REQUEST_LENGTH}
        value={text}
        disabled={asking}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            e.currentTarget.form?.requestSubmit();
          }
        }}
      />
      <div className="pipe-ask-row">
        <button
          type="submit"
          className={`mini-btn${empty ? '' : ' accent'}`}
          disabled={disabled || empty || asking}
          title="Turn the text into steps. Works without internet; nothing runs yet."
        >
          <ListPlus size={13} />
          <span>Build Steps</span>
        </button>
        {!server.enabled ? (
          <button
            type="button"
            className="mini-btn"
            onClick={() => useUiPrefsStore.getState().openSettingsTab('assistant')}
            title="Optional: connect an AI, on this computer or online, for sentences Build Steps does not understand"
          >
            <Sparkles size={13} />
            <span>Set Up AI…</span>
          </button>
        ) : asking ? (
          <button type="button" className="mini-btn" onClick={cancelServerAction}>
            <Loader2 size={13} className="spin" />
            <span>Cancel</span>
          </button>
        ) : (
          <button
            type="button"
            className="mini-btn"
            disabled={disabled || empty}
            onClick={() => void askServerAction(text)}
            title={`Sends this text, with cloud sizes and field names, to ${server.model} at ${server.baseUrl}. Points, names and locations stay here.`}
          >
            <Sparkles size={13} />
            <span>Ask AI</span>
          </button>
        )}
      </div>
      {current && (
        <div className="pipe-reply" role="status">
          {current.note && <p className={current.failed ? 'is-bad' : ''}>{current.note}</p>}
          {current.failed && !current.note && (
            <p className="is-bad">
              No step was found in this text. Use other words{server.enabled ? ', press Ask AI,' : ''} or start from one of these:
            </p>
          )}
          {current.notes.map((n) => (
            <p key={n} className="is-bad">
              {n}
            </p>
          ))}
          {!current.failed && current.notUnderstood.length > 0 && (
            <p className="is-bad">Not used: {current.notUnderstood.map((t) => `“${t}”`).join(', ')}. Check the steps below.</p>
          )}
          {!current.failed && !disabled && (
            <p>
              {done
                ? 'Done. Type what comes next: it goes on from the cloud selected in the DB Tree.'
                : `${current.steps === 1 ? 'The step is' : `The ${current.steps} steps are`} listed below. Click a step to change its settings, then press Run Recipe.`}
            </p>
          )}
        </div>
      )}
      {showExamples && (
        <div className="pipe-examples">
          {!current && <span className="pipe-examples-title">Click one to try it:</span>}
          {examples.map((t) => (
            <button key={t} type="button" className="say-chip" disabled={disabled} onClick={() => void buildFromTextAction(t)}>
              {t}
            </button>
          ))}
        </div>
      )}
    </form>
  );
};

const StepCard: React.FC<{
  step: PipeStep;
  index: number;
  count: number;
  plan: StepPlan;
  advice: readonly Advice[];
  open: boolean;
  inputs: PipelineInputs;
  onToggleOpen: () => void;
}> = ({ step, index, count, plan, advice, open, inputs, onToggleOpen }) => {
  const { moveStep, setStepEnabled, setStepParam } = usePipelineStore.getState();
  const target = usePipelineStore((s) => currentExportTarget(s, step, inputs.input?.id ?? null));
  const def = pipeOp(step.op);
  const params = def.params.filter((p) => paramApplies(p, step.params));
  const bodyId = `${step.id}-settings`;
  const text = planText(plan);
  return (
    <li className={`pipe-step is-${plan.state}`}>
      <StepMark plan={plan} index={index} />
      <div className="pipe-card">
        <div className="pipe-card-head">
          <button
            type="button"
            className="pipe-card-title"
            aria-expanded={open}
            aria-controls={bodyId}
            title={def.hint}
            onClick={onToggleOpen}
          >
            <span className="pipe-card-name truncate">{def.label}</span>
            <span className="pipe-card-text" title={text}>
              {text}
            </span>
          </button>
          <button
            type="button"
            role="switch"
            aria-checked={step.enabled}
            aria-label={`Use step ${index + 1}, ${def.label}`}
            title={step.enabled ? 'Skip this step' : 'Use this step'}
            className="ui-switch"
            onClick={() => setStepEnabled(step.id, !step.enabled)}
          >
            <span className="ui-switch-thumb" />
          </button>
        </div>
        {advice.map((a) => (
          <AdviceRow key={a.text} stepId={step.id} advice={a} />
        ))}
        {open && (
          <div id={bodyId} className="pipe-card-body">
            {params.map((p) => (
              <ParamRow
                key={p.id}
                stepId={step.id}
                def={p}
                value={step.params[p.id]}
                fields={() => fieldsBefore(usePipelineStore.getState().recipe, inputs, step.id)}
                onChange={(v) => setStepParam(step.id, p.id, v)}
              />
            ))}
            {step.op === 'export' && (
              <div className="ctrl-row">
                <span className="pipe-target truncate" title={target ?? undefined}>
                  {target ? target.split(/[\\/]/).pop() : 'Asks where to save on Run'}
                </span>
                <button
                  type="button"
                  className="mini-btn"
                  disabled={!inputs.input}
                  onClick={() => inputs.input && void chooseExportTargetAction(step, inputs.input)}
                >
                  Choose File…
                </button>
              </div>
            )}
            {def.note && <p className="pipe-note">{def.note}</p>}
            {params.length === 0 && <p className="pipe-note">{def.hint}. This step has no settings.</p>}
            <div className="pipe-card-actions">
              <button
                type="button"
                className="mini-btn"
                title="Move up"
                aria-label="Move step up"
                disabled={index === 0}
                onClick={() => moveStep(step.id, -1)}
              >
                <ChevronUp size={13} />
              </button>
              <button
                type="button"
                className="mini-btn"
                title="Move down"
                aria-label="Move step down"
                disabled={index === count - 1}
                onClick={() => moveStep(step.id, 1)}
              >
                <ChevronDown size={13} />
              </button>
              <button type="button" className="mini-btn danger" onClick={() => removeStepAction(step.id)}>
                <X size={13} />
                <span>Remove</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </li>
  );
};

const InputRow: React.FC<{
  id: string;
  label: string;
  title: string;
  options: readonly SceneEntity[];
  value: SceneEntity | null;
  onChange: (id: string) => void;
}> = ({ id, label, title, options, value, onChange }) => (
  <div className="ctrl-row">
    <label htmlFor={id} title={title}>
      {label}
    </label>
    <select id={id} value={value?.id ?? ''} title={value?.name ?? title} onChange={(e) => onChange(e.target.value)}>
      {!value && <option value="">Choose…</option>}
      {options.map((e) => (
        <option key={e.id} value={e.id}>
          {e.name}
        </option>
      ))}
    </select>
  </div>
);

export const PipelinePanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const lostIds = useLostItemsStore((s) => s.ids); // read by the lists below; a crash changes nothing else
  const pipe = usePipelineStore();
  const { recipe, running } = pipe;
  const { steps } = recipe;
  const cancelling = useJobStore((s) => s.jobs.some((j) => j.id === pipe.jobId && j.status === 'cancelling'));
  const [openStepId, setOpenStepId] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ kind: 'add' | 'presets'; x: number; y: number } | null>(null);

  const { inputId, refCloudId, refMeshId } = pipe;
  const inputs = useMemo(
    () => resolvePipelineInputs(entities, selectedIds, { inputId, refCloudId, refMeshId }),
    [entities, lostIds, selectedIds, inputId, refCloudId, refMeshId]
  );
  const plan = planPipeline(pipe, inputs);
  const enabled = steps.filter((s) => s.enabled);
  const needsCloud = enabled.some((s) => stepNeeds(s) === 'cloud');
  const needsMesh = enabled.some((s) => stepNeeds(s) === 'mesh');
  const blocked = pipelineBlockReason(recipe, inputs);
  const spacing = useAssistantStore((s) => s.spacing);
  const measuring = useAssistantStore((s) => s.measuring);
  const advice = pipelineAdvice(steps, inputs, spacing, plan);

  // The step that failed shows its settings: that is where the fix is.
  const failedId = pipe.failure?.stepId ?? null;
  useEffect(() => {
    if (failedId) setOpenStepId(failedId);
  }, [failedId]);

  const openMenu = (kind: 'add' | 'presets') => (e: React.MouseEvent<HTMLButtonElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setMenu({ kind, x: r.left, y: r.bottom + 4 });
  };
  const addStep = (op: PipeStep['op']) => {
    usePipelineStore.getState().addStep(op);
    setOpenStepId(usePipelineStore.getState().recipe.steps.at(-1)?.id ?? null);
  };
  const addItems = PIPE_OPS.flatMap((op, i): ContextMenuEntry[] => [
    ...(i > 0 && PIPE_OPS[i - 1].group !== op.group ? [{ kind: 'separator' as const, id: `sep-${op.id}` }] : []),
    { kind: 'item', id: op.id, label: op.label, icon: <Plus size={14} />, tone: GROUP_TONE[op.group], onSelect: () => addStep(op.id) },
  ]);
  const presetItems = RECIPE_PRESETS.map((p): ContextMenuEntry => ({
    kind: 'item',
    id: p.id,
    label: p.name,
    icon: <ListPlus size={14} />,
    tone: 'process',
    onSelect: () => loadRecipeAction(presetRecipe(p), `Loaded recipe ${p.name}`),
  }));

  return (
    <div className="panel-body pipe-panel">
      <fieldset className="pipe-scroll" disabled={running}>
        <DescribeBox
          disabled={running}
          hasSteps={steps.length > 0}
          done={enabled.length > 0 && enabled.every((s) => plan[s.id].state === 'ready')}
        />

        {steps.length === 0 ? (
          <section className="section-card">
            <div className="section-title">Or Choose the Steps Yourself</div>
            <div className="pipe-start">
              <button type="button" className="mini-btn" onClick={openMenu('presets')}>
                <ListPlus size={13} />
                <span>Ready-Made Recipe</span>
              </button>
              <button type="button" className="mini-btn" onClick={openMenu('add')}>
                <Plus size={13} />
                <span>Add Step</span>
              </button>
              <button type="button" className="mini-btn" onClick={() => void openPipelineAction()}>
                <FolderOpen size={13} />
                <span>Open Saved…</span>
              </button>
            </div>
          </section>
        ) : (
          <>
            <section className="section-card">
              <div className="section-title">Recipe</div>
              <input
                className="search-input pipe-name"
                type="text"
                aria-label="Recipe name"
                value={recipe.name}
                maxLength={120}
                spellCheck={false}
                onChange={(e) => pipe.setRecipeInfo({ name: e.target.value })}
                onBlur={() => recipe.name.trim() === '' && pipe.setRecipeInfo({ name: 'New recipe' })}
              />
              <div className="pipe-file-row">
                <button type="button" className="mini-btn" onClick={openMenu('presets')} title="Start from a ready-made recipe">
                  <ListPlus size={13} />
                  <span>Ready-made</span>
                </button>
                <button type="button" className="mini-btn" onClick={() => void openPipelineAction()} title="Open a saved recipe">
                  <FolderOpen size={13} />
                  <span>Open…</span>
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  disabled={steps.length === 0}
                  onClick={() => void savePipelineAction()}
                  title="Save this recipe to a file, to use it again or share it"
                >
                  <Save size={13} />
                  <span>Save…</span>
                </button>
              </div>
              {recipe.description && <p className="pipe-note">{recipe.description}</p>}
              <InputRow
                id="pipe-input"
                label="Run on"
                title="The cloud the first step starts from. It is never changed."
                options={pipelineClouds(entities)}
                value={inputs.input}
                onChange={(id) => pipe.setInputs({ inputId: id })}
              />
              {needsCloud && (
                <InputRow
                  id="pipe-ref-cloud"
                  label="Reference cloud"
                  title="The cloud that is compared with, aligned to or merged. It is never changed."
                  options={pipelineClouds(entities).filter((e) => e.id !== inputs.input?.id)}
                  value={inputs.refCloud}
                  onChange={(id) => pipe.setInputs({ refCloudId: id })}
                />
              )}
              {needsMesh && (
                <InputRow
                  id="pipe-ref-mesh"
                  label="Reference mesh"
                  title="The mesh distances are measured to. It is never changed."
                  options={pipelineMeshes(entities)}
                  value={inputs.refMesh}
                  onChange={(id) => pipe.setInputs({ refMeshId: id })}
                />
              )}
            </section>

            <section className="section-card">
              <div className="section-title">Steps</div>
              <ol className="pipe-steps">
                {steps.map((step, i) => (
                  <StepCard
                    key={step.id}
                    step={step}
                    index={i}
                    count={steps.length}
                    plan={plan[step.id]}
                    advice={advice[step.id] ?? []}
                    open={openStepId === step.id}
                    inputs={inputs}
                    onToggleOpen={() => setOpenStepId(openStepId === step.id ? null : step.id)}
                  />
                ))}
              </ol>
              <div className="pipe-file-row pipe-step-row">
                <button type="button" className="mini-btn" disabled={steps.length >= MAX_PIPE_STEPS} onClick={openMenu('add')}>
                  <Plus size={13} />
                  <span>Add Step</span>
                </button>
                {inputs.input && !isMeasured(inputs, spacing) && (
                  <button
                    type="button"
                    className="mini-btn"
                    disabled={measuring}
                    onClick={() => void measureInputsAction()}
                    title="Measure how close together the points are, and point out settings that do not fit"
                  >
                    <Ruler size={13} />
                    <span>{measuring ? 'Measuring…' : 'Check Settings'}</span>
                  </button>
                )}
              </div>
            </section>
          </>
        )}
      </fieldset>

      {(steps.length > 0 || running || hasPipelineResults()) && (
        <div className="pipe-foot">
          {!running && hasPipelineResults() && (
            <div className="pipe-kept">
              <span title="Steps that did not change are not computed again. Clearing frees their memory; clouds in the DB Tree stay.">
                Results kept for the next run
              </span>
              <button type="button" className="mini-btn" onClick={clearPipelineResultsAction}>
                Clear
              </button>
            </div>
          )}
          <ToggleSwitch
            label="Replace the last result"
            description="Unless you changed it"
            checked={pipe.replaceLast}
            disabled={running}
            onChange={pipe.setReplaceLast}
          />
          {running ? (
            <button
              type="button"
              className="btn-primary"
              disabled={pipe.jobId === null || cancelling}
              onClick={() => pipe.jobId && useJobStore.getState().cancelJob(pipe.jobId)}
            >
              <Square size={13} />
              <span>{cancelling ? 'Stopping…' : 'Stop'}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn-primary"
              disabled={blocked !== ''}
              title={blocked}
              onClick={() => void runPipelineAction()}
            >
              <Play size={13} />
              <span>Run Recipe</span>
            </button>
          )}
          {!running && <RunHint reason={blocked} />}
        </div>
      )}

      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.kind === 'add' ? addItems : presetItems} onClose={() => setMenu(null)} />}
    </div>
  );
};
