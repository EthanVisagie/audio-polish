import { Settings } from "lucide-react";

interface Props {
  fileName: string | null;
  onToggleSettings: () => void;
  settingsOpen: boolean;
}

export default function TopBar({ fileName, onToggleSettings, settingsOpen }: Props) {
  return (
    <header className="topbar">
      <div className="brand">Audio Polish</div>
      <div className="topbar-file mono" title={fileName ?? ""}>
        {fileName}
      </div>
      <div className="topbar-right">
        <button
          className={"icon-btn" + (settingsOpen ? " active" : "")}
          aria-label="Settings"
          data-settings-toggle
          onClick={onToggleSettings}
        >
          <Settings size={14} />
        </button>
      </div>
    </header>
  );
}
