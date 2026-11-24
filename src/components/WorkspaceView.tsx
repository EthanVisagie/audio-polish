import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, Download, Headphones, Pause, Play, RotateCw } from "lucide-react";
import WaveformCanvas from "./WaveformCanvas";
import { MOD } from "../lib/platform";
import type { ListenMode, MediaInfo, ModelStatus, Preset, PreviewResult } from "../types";

export interface WorkspaceBatchProps {
  total: number;
  pendingCount: number;
  selectedCustom: boolean;
  running: { index: number; total: number; loading: boolean } | null;
  onUnlink: () => void;
  onApplyAll: () => void;
  onSkip: () => void;
  switching: boolean;
}

interface Props {
  media: MediaInfo;
  preset: Preset;
  strength: number;
  listenMode: ListenMode;
  loopSec: number;
  bracketStart: number;
  preview: PreviewResult | null;
  previewLoading: boolean;
  previewProgress: number;
  position: number;
  playing: boolean;
  cleaning: boolean;
  progress: number;
  etaSec: number | null;
  cachedPresets: Preset[];
  models: ModelStatus[];
  batch?: WorkspaceBatchProps;
  onPreset: (p: Preset) => void;
  onStrength: (s: number) => void;
  onListenMode: (m: ListenMode) => void;
  onLoop: (s: number) => void;
  onSeek: (t: number) => void;
  onReposition: (t: number) => void;
  onMoveBracket: (start: number) => void;
  onNudge: (dir: number) => void;
  onTogglePlay: () => void;
  onClean: () => void;
  onCancel: () => void;
  onDownload: (p: Preset) => void;
}

export const PRESETS: { id: Preset; label: string }[] = [
  { id: "isolate", label: "Isolate Voice" },
  { id: "enhance", label: "Clean & Enhance" },
  { id: "rescue", label: "Full Rescue" },
];
export const LOOPS = [
  { s: 10, label: "10s" },
  { s: 20, label: "20s" },
  { s: 30, label: "30s" },
  { s: 60, label: "1m" },
];

export const fmt = (s: number) => {
  const t = Math.max(0, Math.floor(s));
  return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
};

const fmtEta = (s: number) => {
  const t = Math.max(1, Math.round(s));
  return t < 60 ? `${t}s` : `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
};

/** Segmented control with a single white thumb that glides (with a hint of spring) between options. */
function Seg<T extends string>({
  className,
  value,
  options,
  onChange,
}: {
  className?: string;
  value: T;
  options: { id: T; label: ReactNode; title?: string }[];
  onChange: (v: T) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const place = () => {
    const el = ref.current;
    if (!el) return;
    const on = el.querySelector<HTMLElement>(".seg-btn.on");
    if (!on) {
      el.style.setProperty("--thumb-o", "0");
      return;
    }
    el.style.setProperty("--thumb-x", `${on.offsetLeft}px`);
    el.style.setProperty("--thumb-w", `${on.offsetWidth}px`);
    el.style.setProperty("--thumb-o", "1");
  };
  useLayoutEffect(place, [value, options.length]);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // enable the glide only after the first placement so the thumb never flies in on mount
    const raf = requestAnimationFrame(() => el.classList.add("ready"));
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <div className={"seg" + (className ? " " + className : "")} ref={ref}>
      {options.map((o) => (
        <button
          key={o.id}
          className={"seg-btn" + (value === o.id ? " on" : "")}
          aria-pressed={value === o.id}
          title={o.title}
          onClick={() => onChange(o.id)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function WorkspaceView(p: Props) {
  const [loopOpen, setLoopOpen] = useState(false);
  const loopRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!loopOpen) return;
    const h = (e: MouseEvent) => {
      if (loopRef.current && !loopRef.current.contains(e.target as Node)) setLoopOpen(false);
    };
    const k = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLoopOpen(false);
    };
    document.addEventListener("mousedown", h);
    document.addEventListener("keydown", k);
    return () => {
      document.removeEventListener("mousedown", h);
      document.removeEventListener("keydown", k);
    };
  }, [loopOpen]);

  const loopLabel = LOOPS.find((l) => l.s === p.loopSec)?.label ?? `${p.loopSec}s`;
  const pct = Math.round(p.progress);
  const showEta = p.cleaning && pct > 2 && p.etaSec != null && p.etaSec > 0.5 && p.etaSec < 6000;

  const listenOptions: { id: ListenMode; label: ReactNode; title?: string }[] = [
    { id: "original", label: "Original", title: "Original · A (hold to peek)" },
    { id: "cleaned", label: "Cleaned", title: "Cleaned · B (hold to peek)" },
  ];
  if (p.preset === "isolate") {
    listenOptions.push({
      id: "noise",
      label: (
        <>
          <Headphones size={12} />
          Noise only
        </>
      ),
    });
  }

  const batch = p.batch;
  const batchRunning = batch?.running ?? null;
  const showBatchEta = Boolean(batchRunning) && p.etaSec != null && p.etaSec > 0.5 && p.etaSec < 36000;

  const cleanBtnTitle = batch
    ? batchRunning
      ? `Cancel · ${MOD}↵${showBatchEta ? ` · ~${fmtEta(p.etaSec!)} left` : ""}`
      : batch.pendingCount > 0
        ? `Clean All · ${MOD}↵`
        : `Show Results · ${MOD}↵`
    : p.cleaning
      ? `Cancel · ${MOD}↵`
      : `Clean Audio · ${MOD}↵`;

  return (
    <div className={"workspace" + (batchRunning ? " running" : "")}>
      <div className="left-col">
        <div className="presets">
          {PRESETS.map((pr, idx) => {
            const m = p.models.find((x) => x.preset === pr.id);
            const missing = m && !m.installed;
            const active = p.preset === pr.id;
            const cached = !active && !missing && p.cachedPresets.includes(pr.id);
            return (
              <div
                key={pr.id}
                role="button"
                tabIndex={batchRunning ? -1 : 0}
                aria-pressed={active}
                title={`${pr.label} · ${idx + 1}${cached ? " — preview ready" : ""}`}
                className={"preset" + (active ? " active" : "") + (cached ? " cached" : "")}
                onClick={() => p.onPreset(pr.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") p.onPreset(pr.id);
                }}
              >
                <span className="preset-label">{pr.label}</span>
                {missing && !m.downloading && (
                  <button
                    className="preset-dl"
                    aria-label={`Download ${pr.label} model`}
                    title={`Download ${pr.label} model`}
                    onClick={(e) => {
                      e.stopPropagation();
                      p.onDownload(pr.id);
                    }}
                  >
                    <Download size={12} />
                  </button>
                )}
                {missing && m.downloading && (
                  <span className="preset-pct mono">{Math.round(m.progress * (m.progress <= 1 ? 100 : 1))}%</span>
                )}
                {missing && m.downloading && (
                  <span
                    className="preset-bar"
                    style={{ width: `${Math.min(100, m.progress <= 1 ? m.progress * 100 : m.progress)}%` }}
                  />
                )}
              </div>
            );
          })}
        </div>

        <div className="strength">
          <div className="strength-head">
            <span
              className="strength-label"
              title="Double-click to reset to 100%"
              onDoubleClick={() => p.onStrength(100)}
            >
              Strength
            </span>
            <span
              className="strength-val mono tnum"
              title="Double-click to reset to 100%"
              onDoubleClick={() => p.onStrength(100)}
            >
              {p.strength}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={p.strength}
            disabled={Boolean(batchRunning)}
            aria-label="Cleanup strength"
            aria-valuetext={`${p.strength}%`}
            className="strength-slider"
            style={{ "--s": `${p.strength}%` } as React.CSSProperties}
            onChange={(e) => p.onStrength(Number(e.target.value))}
            onDoubleClick={() => p.onStrength(100)}
          />
        </div>

        {batch && (
          <div className={"batch-row" + (!batchRunning && batch.selectedCustom ? " custom" : "")}>
            {batchRunning ? (
              <>
                <span className="batch-scope mono tnum">
                  Clip {batchRunning.index} of {batchRunning.total}
                </span>
                <button className="link-btn" onClick={batch.onSkip}>
                  Skip
                </button>
              </>
            ) : batch.selectedCustom ? (
              <>
                <span className="batch-scope">This clip only</span>
                <button
                  className="link-btn"
                  title={`Use these settings on all ${batch.total} clips · ${MOD}⇧A`}
                  onClick={batch.onApplyAll}
                >
                  Apply to all
                </button>
              </>
            ) : (
              <>
                <span className="batch-scope">Editing all {batch.total}</span>
                <button
                  className="link-btn"
                  title="Give this clip its own settings"
                  onClick={batch.onUnlink}
                >
                  Just this clip
                </button>
              </>
            )}
          </div>
        )}

        <button
          className={"pill white clean-btn" + (p.cleaning ? " cleaning" : "")}
          style={p.cleaning ? ({ "--p": `${Math.max(0, Math.min(100, p.progress))}%` } as React.CSSProperties) : undefined}
          title={cleanBtnTitle}
          onClick={p.cleaning ? p.onCancel : p.onClean}
        >
          <span className="clean-btn-label">
            {batch ? (
              batchRunning ? (
                <>
                  Cancel
                  <span className="tnum">
                    {" "}
                    · {batchRunning.index}/{batchRunning.total}
                  </span>
                  <span className="tnum"> · {batchRunning.loading ? "Preparing" : `${pct}%`}</span>
                </>
              ) : batch.pendingCount > 0 ? (
                `Clean All (${batch.pendingCount})`
              ) : (
                "Show Results"
              )
            ) : p.cleaning ? (
              <>
                Cancel
                {pct > 0 && <span className="tnum"> · {pct}%</span>}
                {showEta && <span className="tnum clean-eta"> · {fmtEta(p.etaSec!)}</span>}
              </>
            ) : (
              "Clean Audio"
            )}
          </span>
        </button>
      </div>

      <div className="right-col">
        <div className={"wave-wrap" + (batch?.switching ? " switching" : "")}>
          <WaveformCanvas
            media={p.media}
            preset={p.preset}
            preview={p.preview}
            previewLoading={p.previewLoading}
            previewProgress={p.previewProgress}
            strength={p.strength}
            listenMode={p.listenMode}
            bracketStart={p.bracketStart}
            loopSec={p.loopSec}
            position={p.position}
            playing={p.playing}
            cleaning={p.cleaning}
            progress={p.progress}
            onSeek={p.onSeek}
            onReposition={p.onReposition}
            onMoveBracket={p.onMoveBracket}
            onNudge={p.onNudge}
          />
        </div>
        <div className="transport">
          <div className="transport-left">
            <button
              className="play-btn"
              aria-label={p.playing ? "Pause" : "Play"}
              title={(p.playing ? "Pause" : "Play") + " · Space"}
              onClick={p.onTogglePlay}
            >
              <span key={p.playing ? "pause" : "play"} className="icon-pop">
                {p.playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
              </span>
            </button>
            <span className="timecode mono">
              {fmt(p.position)} / {fmt(p.media.duration_sec)}
            </span>
            <div className="loop-wrap" ref={loopRef}>
              <button
                className={"loop-pill" + (loopOpen ? " open" : "")}
                title="Loop length · L"
                aria-expanded={loopOpen}
                onClick={() => setLoopOpen((o) => !o)}
              >
                <RotateCw size={12} />
                <span>{loopLabel}</span>
                <ChevronDown size={12} className="loop-chev" />
              </button>
              {loopOpen && (
                <div className="loop-menu">
                  {LOOPS.map((l) => (
                    <button
                      key={l.s}
                      className={l.s === p.loopSec ? "on" : ""}
                      onClick={() => {
                        p.onLoop(l.s);
                        setLoopOpen(false);
                      }}
                    >
                      {l.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
          <Seg className="listen" value={p.listenMode} options={listenOptions} onChange={p.onListenMode} />
        </div>
      </div>
    </div>
  );
}
