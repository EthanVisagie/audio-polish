import { useState } from "react";
import { Check, Copy, FolderOpen } from "lucide-react";
import type { CleanResult } from "../types";

interface Props {
  result: CleanResult;
  copied: boolean;
  onCopy: () => void;
  onExport: () => void;
  onReveal: () => void;
  onBack: () => void;
  onAnother: () => void;
}

export default function DoneView({ result, copied, onCopy, onExport, onReveal, onBack, onAnother }: Props) {
  const [note, setNote] = useState<string | null>(null);
  const flash = (s: string) => {
    setNote(s);
    setTimeout(() => setNote(null), 1600);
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
        onClick={() => {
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
          <div className="file-sub">{note ?? "Click to reveal in folder · or Copy & Paste into your editor"}</div>
        </div>
        <FolderOpen size={15} className="grip" />
      </div>

      <div className="done-actions">
        <button className="pill outline" onClick={onCopy}>
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy File"}
        </button>
        <button className="pill white" onClick={onExport}>
          Export / Save As…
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
