import type { CSSProperties } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { midEllipsis, type QueueItem } from "../lib/queue";

interface Props {
  items: QueueItem[];
  selectedId: string;
  running: { activeId: string; progress: number } | null;
  sheetOpen: boolean;
  onPrev: () => void;
  onNext: () => void;
  onToggleSheet: () => void;
}

export default function QueueSwitcher({
  items,
  selectedId,
  running,
  sheetOpen,
  onPrev,
  onNext,
  onToggleSheet,
}: Props) {
  const idx = Math.max(0, items.findIndex((i) => i.id === selectedId));
  const item = items[idx];
  if (!item) return null;

  const isRunning = running !== null;
  const showBar = isRunning || items.some((i) => i.status === "done" || i.status === "failed");
  const continuous = items.length > 24;
  const doneOrFailed = items.filter((i) => i.status === "done" || i.status === "failed").length;
  const continuousPct =
    items.length > 0
      ? Math.min(100, ((doneOrFailed + (running ? Math.max(0, Math.min(100, running.progress)) / 100 : 0)) / items.length) * 100)
      : 0;

  return (
    <div className="qs">
      <button
        className="qs-nav"
        aria-label="Previous clip"
        title="Previous clip · ["
        disabled={isRunning || idx <= 0}
        onClick={onPrev}
      >
        <ChevronLeft size={14} />
      </button>
      <button
        className={"qs-name" + (sheetOpen ? " open" : "")}
        data-queue-toggle
        aria-haspopup="listbox"
        aria-expanded={sheetOpen}
        aria-label={`Clip ${idx + 1} of ${items.length}, ${item.fileName}. Show queue`}
        title="Show queue · Q"
        onClick={onToggleSheet}
      >
        <span className="qs-label" title={item.fileName}>
          <span key={item.id} className="qs-label-anim">
            {midEllipsis(item.fileName, 34)}
          </span>
        </span>
        <span className="qs-count">
          {idx + 1}/{items.length}
        </span>
      </button>
      <button
        className="qs-nav"
        aria-label="Next clip"
        title="Next clip · ]"
        disabled={isRunning || idx >= items.length - 1}
        onClick={onNext}
      >
        <ChevronRight size={14} />
      </button>

      {showBar && (
        <div className={"qbar" + (continuous ? " continuous" : "")} aria-hidden="true">
          {continuous ? (
            <i
              className="active"
              style={{ "--p": `${continuousPct.toFixed(1)}%` } as CSSProperties}
            />
          ) : (
            items.map((it) => {
              const isActive = running?.activeId === it.id;
              const cls = isActive
                ? "active"
                : it.status === "done"
                  ? "done"
                  : it.status === "failed" || Boolean(it.unreadable)
                    ? "failed"
                    : "";
              const pct = isActive ? Math.max(0, Math.min(100, running!.progress)) : 0;
              return (
                <i
                  key={it.id}
                  className={cls}
                  style={isActive ? ({ "--p": `${pct}%` } as CSSProperties) : undefined}
                />
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
