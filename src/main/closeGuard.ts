/**
 * 12.1b: what happens when the window is asked to close. A file still being written is asked about
 * first (it used to be lost without a word), then unsaved changes, as before. Nothing closes until
 * the writers have stopped and removed their unfinished files.
 */
export interface CloseGuardDeps {
  /** True while an export, a project save or a video is being written. */
  isSaving(): boolean;
  hasUnsavedChanges(): boolean;
  /** Asks about the file being written; true = close anyway. */
  askSaving(): Promise<boolean>;
  askUnsaved(): Promise<'save' | 'discard' | 'cancel'>;
  /** Cancels what is being written and waits, for a limited time, until it is cleaned up. */
  stopSaving(): Promise<void>;
  /** Asks the page to save the project; it calls `closeNow` when that worked. */
  requestProjectSave(): void;
  close(): void;
}

export class CloseGuard {
  private allowed = false;
  private busy = false;

  constructor(private readonly deps: CloseGuardDeps) {}

  /** The window's `close` event. False: the caller must prevent it. */
  mayClose(): boolean {
    if (this.allowed || (!this.deps.isSaving() && !this.deps.hasUnsavedChanges())) return true;
    if (!this.busy) {
      this.busy = true;
      void this.ask()
        .catch((err: unknown) => console.warn('[ComparaNori] Closing failed:', err))
        .finally(() => (this.busy = false));
    }
    return false;
  }

  private async ask(): Promise<void> {
    if (this.deps.isSaving() && !(await this.deps.askSaving())) return;
    if (this.deps.hasUnsavedChanges()) {
      const answer = await this.deps.askUnsaved();
      if (answer === 'cancel') return;
      if (answer === 'save') {
        this.deps.requestProjectSave();
        return;
      }
    }
    await this.closeNow();
  }

  /** Closes without further questions (answered, or the project was just saved). */
  async closeNow(): Promise<void> {
    if (this.allowed) return;
    if (this.deps.isSaving()) await this.deps.stopSaving();
    this.allowed = true;
    this.deps.close();
  }
}
