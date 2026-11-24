import { useEffect, useRef, useState } from "react";
import { Check, Copy, GripVertical, Loader2 } from "lucide-react";
import { fmt } from "./WorkspaceView";
import { MOD } from "../lib/platform";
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

const fmtElapsed = (s: number) =>
  s < 10 ? `${s.toFixed(1)}s` : s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;

/** Faint cleaned-waveform watermark that draws itself across the file card, left → right. */
function CardWave({ data }: { data: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || !data.length) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const dpr = window.devicePixelRatio || 1;
    const r = c.getBoundingClientRect();
    c.width = Math.max(1, Math.round(r.width * dpr));
    c.height = Math.max(1, Math.round(r.height * dpr));
    const barDev = Math.max(1, Math.round(1.5 * dpr));
    const gapDev = Math.max(1, Math.round(2 * dpr));
    const n = Math.floor(c.width / (barDev + gapDev));
    const peak = Math.max(0.05, ...data.map((v) => Math.abs(v)));
    const t0 = performance.now();
    let raf = 0;
    const draw = (t: number) => {
      const prog = reduced ? 1 : Math.min(1, (t - t0 - 180) / 700);
      const eased = 1 - Math.pow(1 - Math.max(0, prog), 3);
      ctx.clearRect(0, 0, c.width, c.height);
      ctx.fillStyle = "rgba(255,255,255,0.075)";
      const shown = Math.floor(n * eased);
      for (let i = 0; i < shown; i++) {
        const v = Math.abs(data[Math.min(data.length - 1, Math.floor((i / n) * data.length))] ?? 0) / peak;
        const bh = Math.max(dpr, Math.round(v * c.height * 0.72));
        ctx.fillRect(i * (barDev + gapDev), Math.round((c.height - bh) / 2), barDev, bh);
      }
      if (prog < 1) raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [data]);
  return <canvas ref={ref} className="card-wave" aria-hidden="true" />;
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
  const noteTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(noteTimer.current), []);
  const flash = (s: string) => {
    setNote(s);
    window.clearTimeout(noteTimer.current);
    noteTimer.current = window.setTimeout(() => setNote(null), 1600);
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

  const secs = Math.max(0, result.elapsed_ms / 1000);
  const rt = secs > 0.05 ? result.duration_sec / secs : 0;
  const stats =
    `${fmt(result.duration_sec)} cleaned in ${fmtElapsed(secs)}` +
    (rt >= 1 ? ` · ${rt >= 10 ? Math.round(rt) : rt.toFixed(1)}× realtime` : "");

  return (
    <div className="done">
      <div className="done-head">
        <div className="done-title">
          <span className="done-mark">
            <Check size={20} strokeWidth={2.5} className="done-check" />
          </span>
          Done
        </div>
        <div className="done-stats mono tnum">{stats}</div>
      </div>

      <div
        className="file-card"
        role="button"
        tabIndex={0}
        title="Drag out, or click to reveal"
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
            e.stopPropagation();
            onReveal();
            flash("Revealed in folder");
          }
        }}
      >
        <CardWave data={result.waveform_clean} />
        <span className="badge mono">{result.extension.replace(".", "").toUpperCase()}</span>
        <div className="file-meta">
          <div className="file-name mono" title={result.file_name}>
            {result.file_name}
          </div>
          <div key={note ?? "hint"} className="file-sub">
            {note ?? "Drag into your editor or folder · Click to reveal"}
          </div>
        </div>
        <GripVertical size={16} className="grip" />
      </div>

      <div className="done-actions">
        <button className="pill outline" title={`Copy File · ${MOD}C`} onClick={onCopy}>
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy File"}
        </button>
        <button className="pill white" title={`Export / Save As · ${MOD}S`} onClick={onExport} disabled={exporting}>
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

      <button className="corner-link left" title="Back to preview · Esc" onClick={onBack}>
        ← Back to preview
      </button>
      <button className="corner-link right" onClick={onAnother}>
        Clean another file
      </button>
    </div>
  );
}
