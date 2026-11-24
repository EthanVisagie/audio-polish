import { ArrowDownToLine } from "lucide-react";

interface Props {
  dragHover: boolean;
  onOpen: () => void;
  onSample: () => void;
}

export default function DropView({ dragHover, onOpen, onSample }: Props) {
  return (
    <div className="drop-wrap">
      <div className={"drop-box" + (dragHover ? " hover" : "")}>
        <ArrowDownToLine size={28} strokeWidth={1.5} className="drop-icon" />
        <div className="drop-title">Drop audio or video here</div>
        <div className="drop-formats mono">MP4, MOV, MKV, WAV, MP3, M4A</div>
        <button className="pill white" onClick={onOpen}>
          Open File
        </button>
        <button className="link-btn" onClick={onSample}>
          or try a sample clip
        </button>
      </div>
    </div>
  );
}
