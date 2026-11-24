import { useCallback, useEffect, useRef, useState } from "react";
import TopBar from "./components/TopBar";
import DropView from "./components/DropView";
import WorkspaceView, { LOOPS } from "./components/WorkspaceView";
import DoneView from "./components/DoneView";
import SettingsPopover from "./components/SettingsPopover";
import * as api from "./lib/tauri";
import type {
  CleanResult,
  ExportSettings,
  HardwareStatus,
  ListenMode,
  MediaInfo,
  ModelStatus,
  Preset,
  PreviewResult,
  RoomTone,
} from "./types";

type View = "drop" | "workspace" | "done";

const pctOf = (p: number) => (p <= 1 ? p * 100 : p);

export default function App() {
  const [view, setView] = useState<View>("drop");
  const [media, setMedia] = useState<MediaInfo | null>(null);
  const [preset, setPreset] = useState<Preset>("enhance");
  const [roomTone, setRoomTone] = useState<RoomTone>("natural");
  const [listenMode, setListenMode] = useState<ListenMode>("cleaned");
  const [loopSec, setLoopSec] = useState(10);
  const [bracketStart, setBracketStart] = useState(0);
  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<CleanResult | null>(null);
  const [copied, setCopied] = useState(false);
  const [settings, setSettings] = useState<ExportSettings | null>(null);
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [dragHover, setDragHover] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const toastTimer = useRef<number | undefined>(undefined);
  const previewSeq = useRef(0);
  const cancelled = useRef(false);

  const showError = useCallback((e: unknown) => {
    const msg = e instanceof Error ? e.message : String(e);
    setToast(msg);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 4000);
  }, []);

  // initial data + events
  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {});
    api.getModelsStatus().then(setModels).catch(() => {});
    api.getHardwareStatus().then(setHardware).catch(() => {});
    const unsubs: Promise<() => void>[] = [
      api.onCleanProgress((e) => setProgress(pctOf(e.progress))),
      api.onModelDownloadProgress((e) =>
        setModels((ms) => ms.map((m) => (m.preset === e.preset ? { ...m, downloading: true, progress: e.progress } : m))),
      ),
      api.onPlaybackPosition((e) => {
        setPosition(e.position_sec);
        setPlaying(e.playing);
      }),
    ];
    return () => {
      unsubs.forEach((u) => u.then((f) => f()));
    };
  }, []);

  const loadPath = useCallback(
    async (path: string | null) => {
      try {
        const info = path ? await api.loadMedia(path) : await api.loadSampleClip();
        const start = Math.max(0, Math.min(info.first_speech_sec || 0, Math.max(0, info.duration_sec - loopSecRef.current)));
        setMedia(info);
        setBracketStart(start);
        setPosition(start);
        setPreview(null);
        setResult(null);
        setPlaying(false);
        setView("workspace");
      } catch (e) {
        showError(e);
      }
    },
    [showError],
  );

  const loopSecRef = useRef(loopSec);
  loopSecRef.current = loopSec;
  const stateRef = useRef({ view, cleaning, loadPath });
  stateRef.current = { view, cleaning, loadPath };

  // native drag & drop
  useEffect(() => {
    const un = api.onFileDrop((e) => {
      if (e.type === "enter" || e.type === "over") setDragHover(true);
      else if (e.type === "leave") setDragHover(false);
      else {
        setDragHover(false);
        const path = e.paths?.[0];
        const ext = path?.split(".").pop()?.toLowerCase() ?? "";
        if (!path || stateRef.current.cleaning) return;
        if (!api.MEDIA_EXTENSIONS.includes(ext)) {
          showError("Unsupported file type");
          return;
        }
        void stateRef.current.loadPath(path);
      }
    });
    return () => {
      un.then((f) => f());
    };
  }, [showError]);

  // debounced preview render
  useEffect(() => {
    if (!media || view !== "workspace") return;
    const seq = ++previewSeq.current;
    const t = window.setTimeout(async () => {
      try {
        const r = await api.renderPreview(preset, bracketStart, Math.min(loopSec, media.duration_sec));
        if (seq !== previewSeq.current) return;
        setPreview(r);
        await api.playbackControl("set_loop", loopSec).catch(() => {});
        await api.playbackControl("set_room_tone", roomTone).catch(() => {});
        await api.playbackControl("set_mode", listenMode).catch(() => {});
      } catch (e) {
        if (seq === previewSeq.current) showError(e);
      }
    }, 300);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [media, preset, bracketStart, loopSec, view]);

  const pc = useCallback(
    (action: api.PlaybackAction, value: number | string | boolean | null = null) =>
      api.playbackControl(action, value).then(
        (s) => {
          setPlaying(s.playing);
          setPosition(s.position_sec);
          return s;
        },
        (e) => {
          showError(e);
          return null;
        },
      ),
    [showError],
  );

  const onPreset = (p: Preset) => {
    setPreset(p);
    if (p !== "isolate" && listenMode === "noise") changeListen("cleaned");
  };
  const changeListen = (m: ListenMode) => {
    setListenMode(m);
    void pc("set_mode", m);
  };
  const changeTone = (r: RoomTone) => {
    setRoomTone(r);
    void pc("set_room_tone", r);
  };
  const changeLoop = (s: number) => {
    setLoopSec(s);
    if (media) setBracketStart((b) => Math.max(0, Math.min(b, media.duration_sec - s)));
    void pc("set_loop", s);
  };
  const pick = (t: number) => {
    if (!media) return;
    const start = Math.max(0, Math.min(t - loopSec / 2, Math.max(0, media.duration_sec - loopSec)));
    setBracketStart(start);
    setPosition(t);
    void pc("seek", t);
  };
  const nudge = (dir: number) => {
    if (!media) return;
    const step = Math.max(1, loopSec / 5);
    const start = Math.max(0, Math.min(bracketStart + dir * step, Math.max(0, media.duration_sec - loopSec)));
    setBracketStart(start);
    setPosition(start);
    void pc("seek", start);
  };
  const togglePlay = () => void pc(playing ? "pause" : "play");

  const download = async (p: Preset) => {
    setModels((ms) => ms.map((m) => (m.preset === p ? { ...m, downloading: true, progress: 0 } : m)));
    try {
      const m = await api.downloadModel(p);
      setModels((ms) => ms.map((x) => (x.preset === p ? m : x)));
    } catch (e) {
      setModels((ms) => ms.map((x) => (x.preset === p ? { ...x, downloading: false } : x)));
      showError(e);
    }
  };

  const clean = async () => {
    if (!media || !settings || cleaning) return;
    const m = models.find((x) => x.preset === preset);
    if (m && !m.installed) {
      showError("Download this model first");
      return;
    }
    cancelled.current = false;
    setCleaning(true);
    setProgress(0);
    void pc("pause");
    try {
      const r = await api.cleanAudio(preset, roomTone, settings);
      setResult(r);
      setView("done");
    } catch (e) {
      if (!cancelled.current) showError(e);
    } finally {
      setCleaning(false);
      setProgress(0);
    }
  };
  const cancel = () => {
    cancelled.current = true;
    api.cancelActiveJob().catch(showError);
  };

  const copyFile = async () => {
    if (!result) return;
    try {
      await api.copyFileToClipboard(result.output_path);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch (e) {
      showError(e);
    }
  };
  const exportAs = async () => {
    if (!result) return;
    try {
      const dest = await api.pickSavePath(result.file_name, result.extension.replace(".", ""));
      if (dest) await api.exportSaveAs(result.output_path, dest);
    } catch (e) {
      showError(e);
    }
  };
  const changeSettings = async (s: ExportSettings) => {
    setSettings(s);
    try {
      setSettings(await api.updateSettings(s));
    } catch (e) {
      showError(e);
    }
  };
  const diagnostics = async () => {
    try {
      const text = await api.copyDiagnostics();
      await navigator.clipboard.writeText(text);
      setToast("Diagnostics copied");
      window.clearTimeout(toastTimer.current);
      toastTimer.current = window.setTimeout(() => setToast(null), 2000);
    } catch (e) {
      showError(e);
    }
  };
  const openFile = async () => {
    try {
      const p = await api.pickMediaFile();
      if (p) await loadPath(p);
    } catch (e) {
      showError(e);
    }
  };
  const another = () => {
    void pc("pause");
    setMedia(null);
    setPreview(null);
    setResult(null);
    setView("drop");
  };

  // keyboard shortcuts
  const kb = useRef<(e: KeyboardEvent) => void>(() => {});
  kb.current = (e) => {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    const mod = e.metaKey || e.ctrlKey;
    if (view === "done") {
      if (mod && e.key.toLowerCase() === "c") {
        e.preventDefault();
        void copyFile();
      }
      return;
    }
    if (view !== "workspace") return;
    if (mod && e.key === "Enter") {
      e.preventDefault();
      if (cleaning) cancel();
      else void clean();
      return;
    }
    if (mod) return;
    if (e.key === " ") {
      e.preventDefault();
      if (t?.tagName === "BUTTON") t.blur();
      togglePlay();
    } else if (e.key.toLowerCase() === "a") changeListen("original");
    else if (e.key.toLowerCase() === "b") changeListen("cleaned");
    else if (e.key === "`") changeListen(listenMode === "original" ? "cleaned" : "original");
    else if (e.key.toLowerCase() === "l") {
      const i = LOOPS.findIndex((l) => l.s === loopSec);
      changeLoop(LOOPS[(i + 1) % LOOPS.length].s);
    } else if (e.shiftKey && e.key === "ArrowLeft") nudge(-1);
    else if (e.shiftKey && e.key === "ArrowRight") nudge(1);
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => kb.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  return (
    <div className="app">
      <TopBar
        fileName={view !== "drop" && media ? media.file_name : null}
        settingsOpen={settingsOpen}
        onToggleSettings={() => setSettingsOpen((o) => !o)}
      />
      <main className="main">
        {view === "drop" && <DropView dragHover={dragHover} onOpen={openFile} onSample={() => loadPath(null)} />}
        {view === "workspace" && media && (
          <WorkspaceView
            media={media}
            preset={preset}
            roomTone={roomTone}
            listenMode={listenMode}
            loopSec={loopSec}
            bracketStart={bracketStart}
            preview={preview}
            position={position}
            playing={playing}
            cleaning={cleaning}
            progress={progress}
            models={models}
            onPreset={onPreset}
            onRoomTone={changeTone}
            onListenMode={changeListen}
            onLoop={changeLoop}
            onPick={pick}
            onTogglePlay={togglePlay}
            onClean={clean}
            onCancel={cancel}
            onDownload={download}
          />
        )}
        {view === "done" && result && (
          <DoneView
            result={result}
            copied={copied}
            onCopy={copyFile}
            onExport={exportAs}
            onReveal={() => api.revealInFolder(result.output_path).catch(showError)}
            onBack={() => setView("workspace")}
            onAnother={another}
          />
        )}
      </main>
      {settingsOpen && (
        <SettingsPopover
          settings={settings}
          models={models}
          hardware={hardware}
          onChange={changeSettings}
          onDownload={download}
          onDiagnostics={diagnostics}
          onClose={() => setSettingsOpen(false)}
        />
      )}
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
