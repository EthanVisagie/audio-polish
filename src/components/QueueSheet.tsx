import { useEffect, useRef, useState, type CSSProperties } from "react";
import { AlertCircle, Check, FolderOpen, Loader2, Minus, Plus, RotateCcw, SkipForward, X } from "lucide-react";
import { fmt } from "./WorkspaceView";
import { prefersReducedMotion } from "../lib/platform";
import {
  customCount,
  differsFromBase,
  midEllipsis,
  shortPresetLabel,
  type QueueItem,
  type QueueState,
} from "../lib/queue";

interface Props {
  queue: QueueState;
  running: { activeId: string; progress: number } | null;
  onSelect: (id: string) => void;
  onRemove: (id: string) => void;
  onRetry: (id: string) => void;
  onSkip: () => void;
  onReveal: (path: string) => void;
  onRelink: (id: string) => void;
  onApplyAll: (id: string) => void;
  onAddFiles: () => void;
  onAddFolder: () => void;
  onRemoveAll: () => void;
  onClose: () => void;
}

const fmtTotal = (sec: number) => {
  const t = Math.max(0, Math.floor(sec));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = t % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
    : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
};

export default function QueueSheet({
  queue,
  running,
  onSelect,
  onRemove,
  onRetry,
  onSkip,
  onReveal,
  onRelink,
  onApplyAll,
  onAddFiles,
  onAddFolder,
  onRemoveAll,
  onClose,
}: Props) {
  const sheetRef = useRef<HTMLDivElement>(null);
  const addRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const [addOpen, setAddOpen] = useState(false);

  const initialIdx = Math.max(
    0,
    queue.items.findIndex((i) => i.id === (running?.activeId ?? queue.selectedId)),
  );
  const [focusIdx, setFocusIdx] = useState(initialIdx);

  // Clamp focusIdx when items change
  useEffect(() => {
    if (focusIdx >= queue.items.length && queue.items.length > 0) {
      setFocusIdx(queue.items.length - 1);
    }
  }, [focusIdx, queue.items.length]);

  // Scroll selected (or active during run) row into view on mount
  useEffect(() => {
    const targetId = running?.activeId ?? queue.selectedId;
    if (!targetId) return;
    const el = rowRefs.current.get(targetId);
    if (el) {
      el.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
      el.focus({ preventScroll: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep active running row scrolled into view and focus index synced as a batch advances
  const activeRunId = running?.activeId ?? null;
  useEffect(() => {
    if (!activeRunId) return;
    const idx = queue.items.findIndex((i) => i.id === activeRunId);
    if (idx >= 0) setFocusIdx(idx);
    const el = rowRefs.current.get(activeRunId);
    if (el) {
      el.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
    }
  }, [activeRunId, queue.items]);

  // Outside mousedown closes sheet (excluding switcher button) & add menu
  useEffect(() => {
    const down = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (addOpen && addRef.current && !addRef.current.contains(t)) {
        setAddOpen(false);
      }
      if (sheetRef.current && !sheetRef.current.contains(t) && !t.closest("[data-queue-toggle]")) {
        onClose();
      }
    };
    document.addEventListener("mousedown", down);
    return () => document.removeEventListener("mousedown", down);
  }, [addOpen, onClose]);

  const handleListKeyDown = (e: React.KeyboardEvent) => {
    const n = queue.items.length;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      if (addOpen) setAddOpen(false);
      else onClose();
      return;
    }
    if (n === 0) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      const next = e.key === "ArrowDown" ? Math.min(n - 1, focusIdx + 1) : Math.max(0, focusIdx - 1);
      setFocusIdx(next);
      const id = queue.items[next]?.id;
      const el = id ? rowRefs.current.get(id) : undefined;
      if (el) {
        el.focus();
        el.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      const item = queue.items[focusIdx];
      if (item && !running) {
        onSelect(item.id);
        onClose();
      }
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      e.stopPropagation();
      const item = queue.items[focusIdx];
      if (item && item.status !== "processing" && item.status !== "loading" && running?.activeId !== item.id) {
        onRemove(item.id);
      }
    }
  };

  const unreadableCount = queue.items.filter((i) => Boolean(i.unreadable)).length;
  const readableItems = queue.items.filter((i) => !i.unreadable);
  const allProbed = readableItems.length > 0 && readableItems.every((i) => i.durationSec != null);
  const totalDur = readableItems.reduce((sum, i) => sum + (i.durationSec ?? 0), 0);
  const cCount = customCount(queue);
  const selectedItem = queue.items.find((i) => i.id === queue.selectedId) ?? queue.items[focusIdx] ?? null;
  const selectedError = selectedItem?.error || selectedItem?.unreadable;

  const renderGlyph = (item: QueueItem, idx: number) => {
    if (item.status === "loading" || item.status === "processing") {
      return <Loader2 size={11} className="spin" />;
    }
    if (item.status === "done") return <Check size={12} className="ok" />;
    if (item.status === "failed" || item.unreadable) return <AlertCircle size={12} className="bad" />;
    if (item.status === "skipped" || item.status === "cancelled") return <Minus size={12} />;
    return <span>{idx + 1}</span>;
  };

  const renderChip = (item: QueueItem) => {
    if (!item.custom || !differsFromBase(item, queue.base)) return <span />;
    const parts: string[] = [];
    if (item.preset !== queue.base.preset) parts.push(shortPresetLabel(item.preset));
    if (item.strength !== queue.base.strength) parts.push(`${item.strength}%`);
    return (
      <button
        className="chip"
        title="Reset to batch settings"
        disabled={Boolean(running)}
        onClick={(e) => {
          e.stopPropagation();
          onRelink(item.id);
        }}
      >
        {parts.join(" · ")}
      </button>
    );
  };

  const renderAction = (item: QueueItem) => {
    const isActive = item.status === "processing" || item.status === "loading" || running?.activeId === item.id;
    if (isActive) {
      return (
        <button
          className="qrow-act sticky"
          aria-label={`Skip ${item.fileName}`}
          title="Skip clip"
          onClick={(e) => {
            e.stopPropagation();
            onSkip();
          }}
        >
          <SkipForward size={12} />
        </button>
      );
    }
    if (item.status === "failed" && !item.unreadable) {
      return (
        <button
          className="qrow-act sticky"
          aria-label={`Retry ${item.fileName}`}
          title="Re-queue clip"
          onClick={(e) => {
            e.stopPropagation();
            onRetry(item.id);
          }}
        >
          <RotateCcw size={12} />
        </button>
      );
    }
    if (item.status === "done" && item.result) {
      const outPath = item.result.output_path;
      return (
        <button
          className="qrow-act"
          aria-label={`Reveal ${item.fileName}`}
          title="Reveal in folder"
          onClick={(e) => {
            e.stopPropagation();
            onReveal(outPath);
          }}
        >
          <FolderOpen size={12} />
        </button>
      );
    }
    return (
      <button
        className="qrow-act"
        aria-label={`Remove ${item.fileName}`}
        title="Remove from queue"
        onClick={(e) => {
          e.stopPropagation();
          onRemove(item.id);
        }}
      >
        <X size={12} />
      </button>
    );
  };

  return (
    <div className="qsheet" ref={sheetRef} onKeyDown={handleListKeyDown}>
      <div className="qsheet-head">
        <span className="mono tnum">
          {queue.items.length} clips · {allProbed ? fmtTotal(totalDur) : "--:--"}
          {unreadableCount > 0 ? ` · ${unreadableCount} unreadable` : ""}
        </span>
        <div ref={addRef} style={{ position: "relative" }}>
          <button
            className={"icon-btn" + (addOpen ? " active" : "")}
            aria-label="Add files or manage queue"
            aria-expanded={addOpen}
            title="Add files or folder"
            onClick={() => setAddOpen((o) => !o)}
          >
            <Plus size={14} />
          </button>
          {addOpen && (
            <div className="loop-menu add-menu">
              <button
                onClick={() => {
                  setAddOpen(false);
                  onAddFiles();
                }}
              >
                Add files…
              </button>
              <button
                onClick={() => {
                  setAddOpen(false);
                  onAddFolder();
                }}
              >
                Add folder…
              </button>
              <div className="add-menu-sep" />
              <button
                disabled={Boolean(running)}
                onClick={() => {
                  setAddOpen(false);
                  onRemoveAll();
                }}
              >
                Remove all
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="qsheet-list" role="listbox" aria-label="Clip queue">
        {queue.items.map((item, idx) => {
          const selected = item.id === queue.selectedId;
          const isProcessing = item.status === "processing" || running?.activeId === item.id;
          const cls =
            "qrow" +
            (running ? " locked" : "") +
            (item.status === "skipped" ? " skipped" : "") +
            (item.unreadable ? " unreadable" : "") +
            (isProcessing ? " processing" : "");
          const pFrac = isProcessing && running ? Math.max(0, Math.min(1, running.progress / 100)) : 0;

          return (
            <div
              key={item.id}
              ref={(el) => {
                if (el) rowRefs.current.set(item.id, el);
                else rowRefs.current.delete(item.id);
              }}
              role="option"
              aria-selected={selected}
              tabIndex={idx === focusIdx ? 0 : -1}
              className={cls}
              title={running ? "Available after cleaning" : item.fileName}
              style={isProcessing ? ({ "--p": String(pFrac) } as CSSProperties) : undefined}
              onFocus={() => setFocusIdx(idx)}
              onClick={() => {
                if (running) return;
                onSelect(item.id);
                onClose();
              }}
            >
              <span className="qrow-idx">{renderGlyph(item, idx)}</span>
              <span className="qrow-name" title={item.fileName}>
                {midEllipsis(item.fileName, 36)}
              </span>
              {renderChip(item)}
              <span className="qrow-dur">{item.durationSec != null ? fmt(item.durationSec) : "--:--"}</span>
              {renderAction(item)}
            </div>
          );
        })}
      </div>

      {selectedError ? (
        <div className="qsheet-foot">
          <span className="err" title={selectedError}>
            <AlertCircle size={11} style={{ color: "var(--err)", verticalAlign: "-1.5px", marginRight: 5 }} />
            {selectedError}
          </span>
        </div>
      ) : cCount > 0 ? (
        <div className="qsheet-foot">
          <span>
            {cCount} {cCount === 1 ? "clip uses" : "clips use"} custom settings
          </span>
          <button
            className="link-btn"
            style={{ margin: 0 }}
            disabled={Boolean(running)}
            onClick={() => {
              if (selectedItem) onApplyAll(selectedItem.id);
            }}
          >
            Apply to all
          </button>
        </div>
      ) : null}
    </div>
  );
}
