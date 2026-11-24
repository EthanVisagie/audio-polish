import { MOD_KEY } from "../lib/platform";

interface Props {
  onClose: () => void;
}

const ROWS: { keys: string[]; label: string }[] = [
  { keys: ["Space"], label: "Play / Pause" },
  { keys: ["A", "B"], label: "Original / Cleaned" },
  { keys: ["Hold A"], label: "Peek, release to return" },
  { keys: ["`"], label: "Flip A ↔ B" },
  { keys: ["1", "2", "3"], label: "Switch preset" },
  { keys: ["L"], label: "Cycle loop length" },
  { keys: ["←", "→"], label: "Nudge bracket" },
  { keys: ["Drag", "Scroll"], label: "Move bracket" },
  { keys: [MOD_KEY, "↵"], label: "Clean / Cancel" },
  { keys: [MOD_KEY, "O"], label: "Open file" },
  { keys: [MOD_KEY, "C"], label: "Copy file (Done)" },
  { keys: [MOD_KEY, "S"], label: "Save as (Done)" },
  { keys: ["[", "]"], label: "Previous / next clip" },
  { keys: ["Q"], label: "Show queue" },
  { keys: [MOD_KEY, "⇧", "A"], label: "Apply to all clips" },
];

export default function ShortcutSheet({ onClose }: Props) {
  return (
    <div className="sheet-scrim" onMouseDown={onClose}>
      <div
        className="sheet"
        role="dialog"
        aria-label="Keyboard shortcuts"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="sheet-head">
          <span>Shortcuts</span>
          <span className="sheet-hint mono">
            <kbd>?</kbd> or <kbd>Esc</kbd> to close
          </span>
        </div>
        <div className="sheet-grid">
          {ROWS.map((r) => (
            <div className="sheet-row" key={r.label}>
              <span className="sheet-keys">
                {r.keys.map((k) => (
                  <kbd key={k} className="mono">
                    {k}
                  </kbd>
                ))}
              </span>
              <span className="sheet-label">{r.label}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
