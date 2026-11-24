import { ArrowDownToLine } from "lucide-react";
import { MOD } from "../lib/platform";

interface Props {
  dragHover: boolean;
  dragLabel: string | null;
  scanning: boolean;
  onOpen: () => void;
  onSample: () => void;
}

export default function DropView({ dragHover, dragLabel, scanning, onOpen, onSample }: Props) {
  return (
    <div className="drop-wrap">
      <div className={"drop-box" + (dragHover ? " hover" : "")}>
        <ArrowDownToLine size={28} strokeWidth={1.5} className="drop-icon" />
        <div className="drop-title">
          {scanning ? (
            <>
              Scanning<span className="drop-s">…</span>
            </>
          ) : dragHover ? (
            dragLabel ?? "Release to open"
          ) : (
            <>
              Drop audio or video file<span className="drop-s">(s)</span> here
            </>
          )}
        </div>
        <div className="drop-formats mono">
          {scanning ? "Finding audio and video files…" : "MP4, MOV, MKV, WAV, MP3, M4A · folders too"}
        </div>
        <button
          className="pill white"
          title={`Open File · ${MOD}O`}
          style={scanning ? { opacity: 0, pointerEvents: "none" } : undefined}
          tabIndex={scanning ? -1 : 0}
          onClick={onOpen}
        >
          Open File
        </button>
        <button
          className="link-btn"
          style={scanning ? { opacity: 0, pointerEvents: "none" } : undefined}
          tabIndex={scanning ? -1 : 0}
          onClick={onSample}
        >
          or try a sample clip
        </button>
      </div>
    </div>
  );
}
