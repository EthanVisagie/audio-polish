import { useEffect, useRef, useState } from "react";
import { AlertCircle, Check, Copy, GripVertical, List, Loader2 } from "lucide-react";
import { CardWave, fmtElapsed } from "./DoneView";
import { fmt } from "./WorkspaceView";
import { MOD } from "../lib/platform";
import { midEllipsis, type QueueItem } from "../lib/queue";
import { useDragThreshold } from "../lib/useDragThreshold";

interface Props {
  items: QueueItem[];
  elapsedMs: number;
  copied: boolean;
  saving: boolean;
  saved: boolean;
  onCopyAll: () => void;
  onSaveAll: () => void;
  onStartDrag: (paths: string[]) => void;
  onReveal: (path: string) => void;
  onRetryFailed: (ids?: string[]) => void;
  onBack: () => void;
  onCleanMore: () => void;
}

function DoneListRow({
  item,
  onStartDrag,
  onReveal,
  onRetry,
}: {
  item: QueueItem;
  onStartDrag: (paths: string[]) => void;
  onReveal: (path: string) => void;
  onRetry: (id: string) => void;
}) {
  const res = item.result;
  const { onMouseDown, consumeDrag } = useDragThreshold(() => {
    if (res) onStartDrag([res.output_path]);
  });

  if (item.status === "done" && res) {
    return (
      <div
        role="listitem"
        className="drow"
        tabIndex={0}
        title="Drag out, or click to reveal"
        onMouseDown={onMouseDown}
        onClick={() => {
          if (consumeDrag()) return;
          onReveal(res.output_path);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onReveal(res.output_path);
          }
        }}
      >
        <Check size={12} style={{ color: "#fff" }} />
        <span className="qrow-name" title={res.file_name}>
          {midEllipsis(res.file_name, 34)}
        </span>
        <span className="qrow-dur">{fmt(res.duration_sec)}</span>
        <GripVertical size={12} className="grip" />
      </div>
    );
  }

  return (
    <div role="listitem" className="drow failed">
      <AlertCircle size={12} style={{ color: "var(--err)" }} />
      <span className="qrow-name" style={{ color: "var(--dim)" }} title={item.fileName}>
        {midEllipsis(item.fileName, 22)}
      </span>
      <span className="drow-err" title={item.error ?? "Failed"}>
        {item.error ?? "Failed"}
      </span>
      <button
        className="link-btn"
        style={{ margin: 0 }}
        onClick={() => onRetry(item.id)}
      >
        Retry
      </button>
    </div>
  );
}

export default function BatchDoneView({
  items,
  elapsedMs,
  copied,
  saving,
  saved,
  onCopyAll,
  onSaveAll,
  onStartDrag,
  onReveal,
  onRetryFailed,
  onBack,
  onCleanMore,
}: Props) {
  const [listMode, setListMode] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const noteTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(noteTimer.current), []);

  const flash = (s: string) => {
    setNote(s);
    window.clearTimeout(noteTimer.current);
    noteTimer.current = window.setTimeout(() => setNote(null), 1600);
  };

  const okItems = items.filter((i) => i.status === "done" && i.result);
  const failedItems = items.filter((i) => i.status === "failed");
  const okPaths = okItems.map((i) => i.result!.output_path);
  const firstRes = okItems[0]?.result;
  const totalDur = okItems.reduce((acc, i) => acc + (i.result?.duration_sec ?? i.durationSec ?? 0), 0);
  const secs = Math.max(0, elapsedMs / 1000);

  const exts = [...new Set(okItems.map((i) => i.result!.extension.replace(".", "").toUpperCase()))];
  const badgeText = `${okItems.length} ${exts.length === 1 ? exts[0] : "MIX"}`;

  const { onMouseDown: onStackMouseDown, consumeDrag: consumeStackDrag } = useDragThreshold(() => {
    if (okPaths.length > 0) onStartDrag(okPaths);
  });

  return (
    <div className="done">
      <div className="done-head">
        <div className="done-title">
          <span className="done-mark">
            <Check size={20} strokeWidth={2.5} className="done-check" />
          </span>
          Done
        </div>
        <div className="done-stats mono tnum">
          {failedItems.length === 0 ? (
            `${okItems.length} ${okItems.length === 1 ? "clip" : "clips"} · ${fmt(totalDur)} cleaned in ${fmtElapsed(secs)}`
          ) : (
            <>
              {okItems.length} of {items.length} cleaned · {fmtElapsed(secs)} · {failedItems.length} failed
              <button
                className="link-btn"
                style={{ margin: "0 0 0 8px", fontSize: "10px" }}
                onClick={() => onRetryFailed()}
              >
                Retry
              </button>
            </>
          )}
        </div>
      </div>

      {!listMode && firstRes ? (
        <div className="stack">
          {okItems.length >= 2 && <div className="stack-ghost g1" aria-hidden="true" />}
          {okItems.length >= 3 && <div className="stack-ghost g2" aria-hidden="true" />}
          <div
            className="file-card"
            role="button"
            tabIndex={0}
            title="Drag all out, or click to reveal"
            onMouseDown={onStackMouseDown}
            onClick={() => {
              if (consumeStackDrag()) return;
              onReveal(firstRes.output_path);
              flash("Revealed in folder");
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                e.stopPropagation();
                onReveal(firstRes.output_path);
                flash("Revealed in folder");
              }
            }}
          >
            <CardWave data={firstRes.waveform_clean} />
            <span className="badge mono">{badgeText}</span>
            <div className="file-meta">
              <div className="file-name mono" title={firstRes.file_name}>
                {midEllipsis(firstRes.file_name, 28)}
                {okItems.length > 1 ? ` +${okItems.length - 1}` : ""}
              </div>
              <div key={note ?? "hint"} className="file-sub">
                {note ?? "Drag all into your editor or folder · Click to reveal"}
              </div>
            </div>
            <GripVertical size={16} className="grip" />
          </div>
        </div>
      ) : (
        <div className="dlist" role="list" aria-label="Cleaned files">
          {items
            .filter((i) => (i.status === "done" && i.result) || i.status === "failed")
            .map((item) => (
              <DoneListRow
                key={item.id}
                item={item}
                onStartDrag={onStartDrag}
                onReveal={onReveal}
                onRetry={(id) => onRetryFailed([id])}
              />
            ))}
        </div>
      )}

      <div className="done-actions">
        <button
          className="pill outline"
          title={`Copy ${okItems.length} Files · ${MOD}C`}
          disabled={okItems.length === 0}
          onClick={onCopyAll}
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : okItems.length === 1 ? "Copy File" : `Copy ${okItems.length} Files`}
        </button>
        <button
          className="pill white"
          title={`Save All To… · ${MOD}S`}
          disabled={saving || okItems.length === 0}
          onClick={onSaveAll}
        >
          {saving ? (
            <>
              <Loader2 size={14} className="spin" />
              Saving…
            </>
          ) : saved ? (
            <>
              <Check size={14} />
              Saved
            </>
          ) : (
            "Save All To…"
          )}
        </button>
        <button
          className="icon-pill"
          aria-pressed={listMode}
          aria-label="Show files"
          title={listMode ? "Show stack" : "Show files"}
          onClick={() => setListMode((m) => !m)}
        >
          <List size={14} />
        </button>
      </div>

      <button className="corner-link left" title="Back to queue · Esc" onClick={onBack}>
        ← Back to queue
      </button>
      <button className="corner-link right" onClick={onCleanMore}>
        Clean more files
      </button>
    </div>
  );
}
