import type React from 'react';

/**
 * Props for a modal backdrop that closes on a click outside the dialog. A click counts only when
 * the press also started on the backdrop: selecting text in a field and releasing the mouse over
 * the backdrop (a drag that ends outside) must not close the dialog and lose what was typed.
 */
export function backdropDismissProps(onClose: () => void): {
  onMouseDown: (e: React.MouseEvent) => void;
  onClick: (e: React.MouseEvent) => void;
} {
  let pressedOnBackdrop = false;
  return {
    onMouseDown: (e) => {
      pressedOnBackdrop = e.target === e.currentTarget;
    },
    onClick: (e) => {
      const close = pressedOnBackdrop && e.target === e.currentTarget;
      pressedOnBackdrop = false;
      if (close) onClose();
    },
  };
}
