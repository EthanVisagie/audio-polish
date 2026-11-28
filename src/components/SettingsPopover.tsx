import { useEffect, useRef, useState } from "react";
import { Download } from "lucide-react";
import type {
  ExportSettings,
  FillerMode,
  FillerModelStatus,
  FillerSensitivity,
  HardwareStatus,
  ModelStatus,
  OutputLocationMode,
  Preset,
} from "../types";

interface Props {
  settings: ExportSettings | null;
  models: ModelStatus[];
  fillerModel: FillerModelStatus | null;
  hardware: HardwareStatus | null;
  cudaBusy: boolean;
  cudaStage: string | null;
  cudaProgress: number;
  cleaning: boolean;
  previewLoading: boolean;
  onChange: (s: ExportSettings) => void;
  onDownload: (p: Preset) => void;
  onDownloadFiller: () => void;
  onInstallCuda: () => void;
  onCancelCuda: () => void;
  onRemoveCuda: () => void;
  onDiagnostics: () => void;
  onClose: () => void;
}

const LOCS: { id: OutputLocationMode; label: string }[] = [
  { id: "next_to_source", label: "Next to original (_cleaned)" },
  { id: "cleaned_subfolder", label: "/Cleaned subfolder (keep name)" },
];

const FILLER_MODES: { id: FillerMode; label: string }[] = [
  { id: "keep_timing", label: "Keep Timing" },
  { id: "tight_cut", label: "Tight Cut" },
];

const FILLER_SENSITIVITIES: { id: FillerSensitivity; label: string }[] = [
  { id: "safe", label: "Safe (0.90)" },
  { id: "balanced", label: "Balanced (0.85)" },
];

const fmtLufs = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));

export default function SettingsPopover({
  settings,
  models,
  fillerModel,
  hardware,
  cudaBusy,
  cudaStage,
  cudaProgress,
  cleaning,
  previewLoading,
  onChange,
  onDownload,
  onDownloadFiller,
  onInstallCuda,
  onCancelCuda,
  onRemoveCuda,
  onDiagnostics,
  onClose,
}: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [editingLufs, setEditingLufs] = useState(false);
  const [lufsDraft, setLufsDraft] = useState("-14");

  useEffect(() => {
    const down = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (ref.current && !ref.current.contains(t) && !t.closest("[data-settings-toggle]")) onClose();
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !editingLufs) onClose();
    };
    document.addEventListener("mousedown", down);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", down);
      document.removeEventListener("keydown", key);
    };
  }, [onClose, editingLufs]);

  const targetLufs = settings?.target_lufs ?? -14;

  const startEditLufs = (e: React.MouseEvent) => {
    e.stopPropagation();
    setLufsDraft(fmtLufs(targetLufs));
    setEditingLufs(true);
  };

  const commitLufs = () => {
    setEditingLufs(false);
    if (!settings) return;
    const raw = parseFloat(lufsDraft.trim());
    if (!Number.isFinite(raw)) return;
    // Allow users to type either "14" or "-14" naturally
    const signed = raw > 0 ? -raw : raw;
    const clamped = Math.max(-30, Math.min(-6, Math.round(signed * 2) / 2));
    if (clamped !== settings.target_lufs) {
      onChange({ ...settings, target_lufs: clamped });
    }
  };

  const toggles: { key: "dual_track" | "wav_only"; label: string }[] = [
    { key: "dual_track", label: "Dual-Track NLE Output" },
    { key: "wav_only", label: "Export WAV Only" },
  ];

  const hw = hardware
    ? `${hardware.backend}${hardware.gpu_name ? " · " + hardware.gpu_name : ""}`
    : "Detecting hardware…";

  return (
    <div className="popover" ref={ref}>
      {settings && (
        <>
          <div className="pop-section">
            {LOCS.map((l) => (
              <button
                key={l.id}
                className={"pop-radio" + (settings.output_location === l.id ? " on" : "")}
                onClick={() => onChange({ ...settings, output_location: l.id })}
              >
                <span className="dot" />
                {l.label}
              </button>
            ))}
          </div>
          <div className="pop-section">
            <div
              className="pop-toggle"
              role="button"
              tabIndex={0}
              onClick={() => {
                if (!editingLufs) onChange({ ...settings, auto_level: !settings.auto_level });
              }}
              onKeyDown={(e) => {
                if (!editingLufs && (e.key === "Enter" || e.key === " ")) {
                  e.preventDefault();
                  onChange({ ...settings, auto_level: !settings.auto_level });
                }
              }}
            >
              <span className="lufs-row">
                <span>Auto-Level</span>
                {editingLufs ? (
                  <span className="lufs-edit mono" onClick={(e) => e.stopPropagation()}>
                    <input
                      type="text"
                      inputMode="decimal"
                      className="lufs-input mono"
                      value={lufsDraft}
                      autoFocus
                      aria-label="Target LUFS"
                      onFocus={(e) => e.currentTarget.select()}
                      onChange={(e) => setLufsDraft(e.target.value)}
                      onBlur={commitLufs}
                      onKeyDown={(e) => {
                        e.stopPropagation();
                        if (e.key === "Enter") commitLufs();
                        else if (e.key === "Escape") setEditingLufs(false);
                      }}
                    />
                    <span>LUFS</span>
                  </span>
                ) : (
                  <span
                    className="lufs-chip mono"
                    title="Double-click to change target LUFS (-30 to -6)"
                    onDoubleClick={startEditLufs}
                  >
                    ({fmtLufs(targetLufs)} LUFS)
                  </span>
                )}
              </span>
              <span className={"switch" + (settings.auto_level ? " on" : "")}>
                <span className="knob" />
              </span>
            </div>
            {toggles.map((t) => (
              <button key={t.key} className="pop-toggle" onClick={() => onChange({ ...settings, [t.key]: !settings[t.key] })}>
                <span>{t.label}</span>
                <span className={"switch" + (settings[t.key] ? " on" : "")}>
                  <span className="knob" />
                </span>
              </button>
            ))}
          </div>
          <div className="pop-section">
            <button
              className="pop-toggle"
              onClick={() => onChange({ ...settings, remove_fillers: !settings.remove_fillers })}
            >
              <span>Remove Fillers (uh/um)</span>
              <span className={"switch" + (settings.remove_fillers ? " on" : "")}>
                <span className="knob" />
              </span>
            </button>
            {settings.remove_fillers && (
              <div className="pop-sub">
                <div className="pop-sub-row">
                  <span className="pop-sub-label">Mode</span>
                  <div className="pop-seg">
                    {FILLER_MODES.map((m) => (
                      <button
                        key={m.id}
                        className={"pop-seg-btn" + (settings.filler_mode === m.id ? " on" : "")}
                        onClick={() => onChange({ ...settings, filler_mode: m.id })}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="pop-hint">
                  {settings.filler_mode === "keep_timing"
                    ? "Fills with room tone · keeps A/V sync"
                    : "Cuts audio & video · re-encodes video"}
                </div>
                <div className="pop-sub-row">
                  <span className="pop-sub-label">Safety</span>
                  <div className="pop-seg">
                    {FILLER_SENSITIVITIES.map((s) => (
                      <button
                        key={s.id}
                        className={"pop-seg-btn" + (settings.filler_sensitivity === s.id ? " on" : "")}
                        onClick={() => onChange({ ...settings, filler_sensitivity: s.id })}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                </div>
                {settings.filler_mode === "tight_cut" && (
                  <button
                    className="pop-toggle pop-sub-toggle"
                    onClick={() => onChange({ ...settings, tighten_pauses: !settings.tighten_pauses })}
                  >
                    <span>Tighten Pauses (&gt;0.7s)</span>
                    <span className={"switch" + (settings.tighten_pauses ? " on" : "")}>
                      <span className="knob" />
                    </span>
                  </button>
                )}
                {fillerModel && !fillerModel.installed && (
                  <div className="pop-sub-row pop-sub-dl">
                    <span className="pop-hint">Model needed ({Math.round(fillerModel.size_mb)} MB)</span>
                    {fillerModel.downloading ? (
                      <span className="pop-model-state mono">
                        {Math.round(fillerModel.progress <= 1 ? fillerModel.progress * 100 : fillerModel.progress)}%
                      </span>
                    ) : (
                      <button className="mini-btn" onClick={onDownloadFiller}>
                        <Download size={11} /> Download
                      </button>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}
      <div className="pop-section">
        {models.map((m) => (
          <div key={m.preset} className="pop-model">
            <span className="pop-model-name">{m.display_name}</span>
            <span className="pop-model-size mono">{Math.round(m.size_mb)} MB</span>
            {m.installed ? (
              <span className="pop-model-state">Installed</span>
            ) : m.downloading ? (
              <span className="pop-model-state mono">{Math.round(m.progress <= 1 ? m.progress * 100 : m.progress)}%</span>
            ) : (
              <button className="mini-btn" onClick={() => onDownload(m.preset)}>
                <Download size={11} /> Download
              </button>
            )}
          </div>
        ))}
        {fillerModel && (
          <div className="pop-model">
            <span className="pop-model-name">{fillerModel.display_name}</span>
            <span className="pop-model-size mono">{Math.round(fillerModel.size_mb)} MB</span>
            {fillerModel.installed ? (
              <span className="pop-model-state">Installed</span>
            ) : fillerModel.downloading ? (
              <span className="pop-model-state mono">
                {Math.round(fillerModel.progress <= 1 ? fillerModel.progress * 100 : fillerModel.progress)}%
              </span>
            ) : (
              <button className="mini-btn" onClick={onDownloadFiller}>
                <Download size={11} /> Download
              </button>
            )}
          </div>
        )}
      </div>
      {hardware?.nvidia_detected && (
        <div className="pop-section">
          <div className="pop-model pop-cuda">
            <span className="pop-model-name">NVIDIA CUDA</span>
            {cudaBusy ? (
              <>
                <span className="pop-model-size mono">
                  {cudaStage === "extracting"
                    ? "Extracting…"
                    : cudaStage === "verifying"
                      ? "Verifying…"
                      : cudaStage === "removing"
                        ? "Removing…"
                        : `${Math.round(Math.max(0, Math.min(1, cudaProgress)) * 100)}%`}
                </span>
                {cudaStage !== "removing" && (
                  <button className="mini-btn" onClick={onCancelCuda}>
                    Cancel
                  </button>
                )}
              </>
            ) : hardware.cuda_installed ? (
              <>
                <span className="pop-model-size mono">{hardware.cuda_active ? "Active" : "Inactive"}</span>
                {hardware.cuda_removable && (
                  <button className="mini-btn" onClick={onRemoveCuda} disabled={cleaning || previewLoading}>
                    Remove
                  </button>
                )}
              </>
            ) : (
              <>
                <span className="pop-model-size mono">1.0 GB</span>
                <button className="mini-btn" onClick={onInstallCuda} disabled={cleaning || previewLoading}>
                  <Download size={11} /> Install
                </button>
              </>
            )}
            {cudaBusy && cudaStage !== "removing" && (
              <span
                className="cuda-bar"
                style={{ width: `${Math.round(Math.max(0, Math.min(1, cudaProgress)) * 100)}%` }}
              />
            )}
          </div>
        </div>
      )}
      <div className="pop-footer">
        <span className="pop-hw mono" title={hw}>
          {hw}
        </span>
        <button className="mini-btn" onClick={onDiagnostics}>
          Copy Diagnostics
        </button>
      </div>
    </div>
  );
}
