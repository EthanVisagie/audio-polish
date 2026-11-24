import { useEffect, useRef, useState } from "react";
import { ChevronDown, Download, Headphones, Pause, Play, RotateCw } from "lucide-react";
import WaveformCanvas from "./WaveformCanvas";
import type { ListenMode, MediaInfo, ModelStatus, Preset, PreviewResult, RoomTone } from "../types";

interface Props {
  media: MediaInfo;
  preset: Preset;
  roomTone: RoomTone;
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
  models: ModelStatus[];
  onPreset: (p: Preset) => void;
  onRoomTone: (r: RoomTone) => void;
  onListenMode: (m: ListenMode) => void;
  onLoop: (s: number) => void;
  onPick: (t: number) => void;
  onTogglePlay: () => void;
  onClean: () => void;
  onCancel: () => void;
  onDownload: (p: Preset) => void;
}

const PRESETS: { id: Preset; label: string }[] = [
  { id: "isolate", label: "Isolate Voice" },
  { id: "enhance", label: "Clean & Enhance" },
  { id: "rescue", label: "Full Rescue" },
];
const TONES: { id: RoomTone; label: string }[] = [
  { id: "natural", label: "Natural" },
  { id: "balanced", label: "Bal" },
  { id: "full", label: "Full" },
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

export default function WorkspaceView(p: Props) {
  const [loopOpen, setLoopOpen] = useState(false);
  const loopRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!loopOpen) return;
    const h = (e: MouseEvent) => {
      if (loopRef.current && !loopRef.current.contains(e.target as Node)) setLoopOpen(false);
    };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [loopOpen]);

  const loopLabel = LOOPS.find((l) => l.s === p.loopSec)?.label ?? `${p.loopSec}s`;
  const pct = Math.round(p.progress);

  return (
    <div className="workspace">
      <div className="left-col">
        <div className="presets">
          {PRESETS.map((pr) => {
            const m = p.models.find((x) => x.preset === pr.id);
            const missing = m && !m.installed;
            return (
              <div
                key={pr.id}
                role="button"
                tabIndex={0}
                className={"preset" + (p.preset === pr.id ? " active" : "")}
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

        <div className="roomtone" style={{ visibility: p.preset === "rescue" ? "hidden" : "visible" }}>
          <span className="roomtone-label">Room Tone</span>
          <div className="seg">
            {TONES.map((t) => (
              <button
                key={t.id}
                className={"seg-btn" + (p.roomTone === t.id ? " on" : "")}
                onClick={() => p.onRoomTone(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <button className="pill white clean-btn" onClick={p.cleaning ? p.onCancel : p.onClean}>
          {p.cleaning ? (pct > 0 ? `Cancel · ${pct}%` : "Cancel") : "Clean Audio"}
        </button>
      </div>

      <div className="right-col">
        <div className="wave-wrap">
          <WaveformCanvas
            media={p.media}
            preset={p.preset}
            preview={p.preview}
            previewLoading={p.previewLoading}
            previewProgress={p.previewProgress}
            listenMode={p.listenMode}
            bracketStart={p.bracketStart}
            loopSec={p.loopSec}
            position={p.position}
            cleaning={p.cleaning}
            progress={p.progress}
            onPick={p.onPick}
          />
        </div>
        <div className="transport">
          <div className="transport-left">
            <button className="play-btn" aria-label={p.playing ? "Pause" : "Play"} onClick={p.onTogglePlay}>
              {p.playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
            </button>
            <span className="timecode mono">
              {fmt(p.position)} / {fmt(p.media.duration_sec)}
            </span>
            <div className="loop-wrap" ref={loopRef}>
              <button className="loop-pill" onClick={() => setLoopOpen((o) => !o)}>
                <RotateCw size={12} />
                <span>{loopLabel}</span>
                <ChevronDown size={12} />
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
          <div className="seg listen">
            <button
              className={"seg-btn" + (p.listenMode === "original" ? " on" : "")}
              onClick={() => p.onListenMode("original")}
            >
              Original
            </button>
            <button
              className={"seg-btn" + (p.listenMode === "cleaned" ? " on" : "")}
              onClick={() => p.onListenMode("cleaned")}
            >
              Cleaned
            </button>
            {p.preset === "isolate" && (
              <button
                className={"seg-btn" + (p.listenMode === "noise" ? " on" : "")}
                onClick={() => p.onListenMode("noise")}
              >
                <Headphones size={12} />
                Noise only
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
