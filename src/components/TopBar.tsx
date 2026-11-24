import type { ReactNode } from "react";
import { Keyboard, Settings } from "lucide-react";

interface Props {
  fileName: string | null;
  center?: ReactNode;
  onToggleSettings: () => void;
  settingsOpen: boolean;
  helpOpen: boolean;
  onToggleHelp: () => void;
}

export default function TopBar({ fileName, center, onToggleSettings, settingsOpen, helpOpen, onToggleHelp }: Props) {
  return (
    <header className="topbar">
      <div className="brand">Audio Polish</div>
      {center !== undefined ? (
        center
      ) : (
        <div className="topbar-file mono" title={fileName ?? ""}>
          {fileName && (
            <span key={fileName} className="topbar-file-name">
              {fileName}
            </span>
          )}
        </div>
      )}
      <div className="topbar-right">
        <button
          className={"icon-btn" + (helpOpen ? " active" : "")}
          aria-label="Keyboard shortcuts"
          title="Keyboard shortcuts · ?"
          onClick={onToggleHelp}
        >
          <Keyboard size={14} />
        </button>
        <button
          className={"icon-btn" + (settingsOpen ? " active" : "")}
          aria-label="Settings"
          title="Settings"
          data-settings-toggle
          onClick={onToggleSettings}
        >
          <Settings size={14} className="gear" />
        </button>
      </div>
    </header>
  );
}
