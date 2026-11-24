import { useEffect, useRef } from "react";
import { Download } from "lucide-react";
import type { ExportSettings, HardwareStatus, ModelStatus, OutputLocationMode, Preset } from "../types";

interface Props {
  settings: ExportSettings | null;
  models: ModelStatus[];
  hardware: HardwareStatus | null;
  onChange: (s: ExportSettings) => void;
  onDownload: (p: Preset) => void;
  onDiagnostics: () => void;
  onClose: () => void;
}

const LOCS: { id: OutputLocationMode; label: string }[] = [
  { id: "next_to_source", label: "Next to original (_cleaned)" },
  { id: "cleaned_subfolder", label: "/Cleaned subfolder (keep name)" },
];

export default function SettingsPopover({ settings, models, hardware, onChange, onDownload, onDiagnostics, onClose }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const down = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (ref.current && !ref.current.contains(t) && !t.closest("[data-settings-toggle]")) onClose();
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("mousedown", down);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", down);
      document.removeEventListener("keydown", key);
    };
  }, [onClose]);

  const toggles: { key: "auto_level" | "dual_track" | "wav_only"; label: string }[] = [
    { key: "auto_level", label: "Auto-Level (-16 LUFS)" },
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
            {toggles.map((t) => (
              <button key={t.key} className="pop-toggle" onClick={() => onChange({ ...settings, [t.key]: !settings[t.key] })}>
                <span>{t.label}</span>
                <span className={"switch" + (settings[t.key] ? " on" : "")}>
                  <span className="knob" />
                </span>
              </button>
            ))}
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
      </div>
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
