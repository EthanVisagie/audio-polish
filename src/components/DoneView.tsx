import { useRef, useState } from "react";
import { Check, Copy, GripVertical, Loader2 } from "lucide-react";
import type { CleanResult } from "../types";

interface Props {
  result: CleanResult;
  copied: boolean;
  exporting: boolean;
  exported: boolean;
  onCopy: () => void;
  onExport: () => void;
  onStartDrag: () => void;
  onReveal: () => void;
  onBack: () => void;
  onAnother: () => void;
}

export default function DoneView({
  result,
  copied,
  exporting,
  exported,
  onCopy,
  onExport,
  onStartDrag,
  onReveal,
  onBack,
  onAnother,
}: Props) {
  const [note, setNote] = useState<string | null>(null);
  const draggedRef = useRef(false);
  const flash = (s: string) => {
    setNote(s);
    window.setTimeout(() => setNote(null), 1600);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const startX = e.clientX;
    const startY = e.clientY;
    draggedRef.current = false;

    const cleanup = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", cleanup);
      window.removeEventListener("blur", cleanup);
    };

    const onMove = (ev: MouseEvent) => {
      if (Math.hypot(ev.clientX - startX, ev.clientY - startY) >= 5) {
        draggedRef.current = true;
        cleanup();
        onStartDrag();
      }
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", cleanup);
    window.addEventListener("blur", cleanup);
  };

  return (
    <div className="done">
      <div className="done-title">
        <Check size={20} strokeWidth={2.5} /> Done
      </div>

      <div
        className="file-card"
        role="button"
        tabIndex={0}
        onMouseDown={handleMouseDown}
        onClick={() => {
          if (draggedRef.current) {
            draggedRef.current = false;
            return;
          }
          onReveal();
          flash("Revealed in folder");
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onReveal();
            flash("Revealed in folder");
          }
        }}
      >
        <span className="badge mono">{result.extension.replace(".", "").toUpperCase()}</span>
        <div className="file-meta">
          <div className="file-name mono" title={result.file_name}>
            {result.file_name}
          </div>
          <div className="file-sub">{note ?? "Drag into your editor or folder · Click to reveal"}</div>
        </div>
        <GripVertical size={16} className="grip" />
      </div>

      <div className="done-actions">
        <button className="pill outline" onClick={onCopy}>
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy File"}
        </button>
        <button className="pill white" onClick={onExport} disabled={exporting}>
          {exporting ? (
            <>
              <Loader2 size={14} className="spin" />
              Saving…
            </>
          ) : exported ? (
            <>
              <Check size={14} />
              Saved
            </>
          ) : (
            "Export / Save As…"
          )}
        </button>
      </div>

      <button className="corner-link left" onClick={onBack}>
        ← Back to preview
      </button>
      <button className="corner-link right" onClick={onAnother}>
        Clean another file
      </button>
    </div>
  );
}
