import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import TopBar from "./components/TopBar";
import DropView from "./components/DropView";
import WorkspaceView, { LOOPS, PRESETS } from "./components/WorkspaceView";
import DoneView from "./components/DoneView";
import SettingsPopover from "./components/SettingsPopover";
import ShortcutSheet from "./components/ShortcutSheet";
import * as api from "./lib/tauri";
import { loadPref, savePref } from "./lib/platform";
import type {
  CleanResult,
  ExportSettings,
  HardwareStatus,
  ListenMode,
  MediaInfo,
  ModelStatus,
  Preset,
  PreviewResult,
} from "./types";

type View = "drop" | "workspace" | "done";

const pctOf = (p: number) => (p <= 1 ? p * 100 : p);
const isPreset = (v: unknown): v is Preset => v === "isolate" || v === "enhance" || v === "rescue";
const isStrength = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 100;
const isLoopSec = (v: unknown): v is number => typeof v === "number" && LOOPS.some((l) => l.s === v);

function previewCacheKey(mediaPath: string, durationSec: number, preset: Preset, start: number, loop: number) {
  const clampedStart = Math.max(0, Math.min(start, Math.max(0, durationSec - 0.5)));
  const clampedDur = Math.min(
    Math.max(1, Math.min(60, Math.min(loop, durationSec))),
    Math.max(1, durationSec - clampedStart),
  );
  return `${mediaPath}|${preset}|${Math.round(clampedStart * 10)}|${Math.round(clampedDur * 10)}`;
}

export default function App() {
  const [view, setView] = useState<View>("drop");
  const [media, setMedia] = useState<MediaInfo | null>(null);
  const [preset, setPreset] = useState<Preset>(() => loadPref("preset", isPreset, "enhance"));
  const [strength, setStrength] = useState<number>(() => Math.round(loadPref("strength", isStrength, 100)));
  const [listenMode, setListenMode] = useState<ListenMode>("cleaned");
  const [loopSec, setLoopSec] = useState<number>(() => loadPref("loopSec", isLoopSec, 10));
  const [bracketStart, setBracketStart] = useState(0);
  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewProgress, setPreviewProgress] = useState(0);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [etaSec, setEtaSec] = useState<number | null>(null);
  const [result, setResult] = useState<CleanResult | null>(null);
  const [copied, setCopied] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exported, setExported] = useState(false);
  const [settings, setSettings] = useState<ExportSettings | null>(null);
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [dragHover, setDragHover] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [cacheVer, setCacheVer] = useState(0);

  const toastTimer = useRef<number | undefined>(undefined);
  const exportTimer = useRef<number | undefined>(undefined);
  const previewSeq = useRef(0);
  const cancelled = useRef(false);
  const playingRef = useRef(false);
  playingRef.current = playing;
  const presetRef = useRef<Preset>(preset);
  presetRef.current = preset;
  const bracketStartRef = useRef(bracketStart);
  bracketStartRef.current = bracketStart;
  const resultRef = useRef<CleanResult | null>(result);
  resultRef.current = result;
  const strengthRef = useRef<number>(strength);
  strengthRef.current = strength;
  const strengthSendingRef = useRef(false);
  const strengthPendingRef = useRef<number | null>(null);
  const listenModeRef = useRef<ListenMode>(listenMode);
  listenModeRef.current = listenMode;
  const exportLockRef = useRef(false);
  const isDraggingOutRef = useRef(false);
  const dragOutCooldownRef = useRef<number | undefined>(undefined);
  const wasPlayingRef = useRef(false);
  const cachedKeysRef = useRef<Set<string>>(new Set());
  const prevPresetRef = useRef<Preset>(preset);
  const dragIconRef = useRef<string | null>(null);
  const peekRef = useRef<{ key: string; prev: ListenMode; at: number } | null>(null);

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
    api
      .getDragIconPath()
      .then((p) => {
        dragIconRef.current = p;
      })
      .catch(() => {});
    const unsubs: Promise<() => void>[] = [
      api.onCleanProgress((e) => {
        setProgress(pctOf(e.progress));
        setEtaSec(e.eta_sec ?? null);
      }),
      api.onPreviewProgress((e) => {
        if (e.preset === presetRef.current && Math.abs(e.start_sec - bracketStartRef.current) < 0.25) {
          setPreviewProgress(Math.max(0, Math.min(1, e.progress)));
        }
      }),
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
        cachedKeysRef.current.clear();
        setCacheVer((v) => v + 1);
        wasPlayingRef.current = false;
        setMedia(info);
        setBracketStart(start);
        setPosition(start);
        setPreview(null);
        setPreviewLoading(true);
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

  // native drag & drop (ignoring self-drops when dragging finished file out of DoneView)
  useEffect(() => {
    const normPath = (p: string) => p.replace(/\//g, "\\").toLowerCase();
    const un = api.onFileDrop((e) => {
      if (isDraggingOutRef.current) {
        setDragHover(false);
        return;
      }
      if (e.type === "enter" || e.type === "over") setDragHover(true);
      else if (e.type === "leave") setDragHover(false);
      else {
        setDragHover(false);
        const path = e.paths?.[0];
        const ext = path?.split(".").pop()?.toLowerCase() ?? "";
        if (!path || stateRef.current.cleaning) return;
        if (
          stateRef.current.view === "done" &&
          resultRef.current &&
          normPath(path) === normPath(resultRef.current.output_path)
        ) {
          return;
        }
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

  // preview render (instant on cached A/B/C preset switches; pause + loading indicator on misses)
  useEffect(() => {
    if (!media || view !== "workspace") return;
    const seq = ++previewSeq.current;
    const cacheKey = previewCacheKey(media.path, media.duration_sec, preset, bracketStart, loopSec);
    const likelyCached = cachedKeysRef.current.has(cacheKey);
    const presetChanged = prevPresetRef.current !== preset;
    prevPresetRef.current = preset;

    let spinnerTimer: number | undefined;
    if (likelyCached) {
      // Cache hit swaps live in ~2ms; only show spinner if Rust evicted it and actually re-renders
      spinnerTimer = window.setTimeout(() => {
        if (seq === previewSeq.current) {
          setPreview(null);
          setPreviewProgress(0);
          setPreviewLoading(true);
        }
      }, 90);
    } else {
      if (playingRef.current) {
        wasPlayingRef.current = true;
        setPlaying(false);
        void api.playbackControl("pause", null).catch(() => {});
      }
      setPreview(null);
      setPreviewProgress(0);
      setPreviewLoading(true);
    }

    const delayMs = likelyCached || presetChanged ? 0 : 180;
    const t = window.setTimeout(async () => {
      try {
        const shouldResume = playingRef.current || wasPlayingRef.current;
        const r = await api.renderPreview(preset, bracketStart, Math.min(loopSec, media.duration_sec));
        if (seq !== previewSeq.current) return;
        window.clearTimeout(spinnerTimer);
        if (!cachedKeysRef.current.has(cacheKey)) {
          cachedKeysRef.current.add(cacheKey);
          setCacheVer((v) => v + 1);
        }
        setPreview(r);
        setPreviewProgress(0);
        setPreviewLoading(false);
        await api.playbackControl("set_loop", true).catch(() => {});
        if (seq !== previewSeq.current) return;
        await api.playbackControl("set_strength", strengthRef.current / 100).catch(() => {});
        if (seq !== previewSeq.current) return;
        const s = await api.playbackControl("set_mode", listenModeRef.current).catch(() => null);
        if (seq !== previewSeq.current) return;
        if (s) setPosition(s.position_sec);
        if (wasPlayingRef.current || (shouldResume && s && !s.playing)) {
          wasPlayingRef.current = false;
          const ps = await api.playbackControl("play", null).catch(() => null);
          if (ps && seq === previewSeq.current) {
            setPlaying(ps.playing);
            setPosition(ps.position_sec);
          }
        }
      } catch (e) {
        if (seq !== previewSeq.current) return;
        window.clearTimeout(spinnerTimer);
        setPreviewProgress(0);
        setPreviewLoading(false);
        wasPlayingRef.current = false;
        const msg = e instanceof Error ? e.message : String(e);
        if (msg !== "Cancelled") showError(e);
      }
    }, delayMs);
    return () => {
      window.clearTimeout(t);
      window.clearTimeout(spinnerTimer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [media, preset, bracketStart, loopSec, view]);

  const cachedPresets = useMemo<Preset[]>(() => {
    void cacheVer;
    if (!media) return [];
    return PRESETS.filter((pr) =>
      cachedKeysRef.current.has(previewCacheKey(media.path, media.duration_sec, pr.id, bracketStart, loopSec)),
    ).map((pr) => pr.id);
  }, [media, bracketStart, loopSec, cacheVer]);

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
    savePref("preset", p);
    if (p !== "isolate" && listenModeRef.current === "noise") changeListen("cleaned");
  };
  const changeListen = (m: ListenMode) => {
    setListenMode(m);
    void pc("set_mode", m);
  };
  const flushStrengthIpc = useCallback(async () => {
    if (strengthSendingRef.current) return;
    strengthSendingRef.current = true;
    try {
      while (strengthPendingRef.current !== null) {
        const next = strengthPendingRef.current;
        strengthPendingRef.current = null;
        await api.playbackControl("set_strength", next / 100).catch(() => {});
      }
    } finally {
      strengthSendingRef.current = false;
    }
  }, []);

  const changeStrength = (s: number) => {
    const clamped = Math.max(0, Math.min(100, Math.round(s)));
    setStrength(clamped);
    savePref("strength", clamped);
    strengthPendingRef.current = clamped;
    void flushStrengthIpc();
  };
  const changeLoop = (s: number) => {
    setLoopSec(s);
    savePref("loopSec", s);
    if (media) setBracketStart((b) => Math.max(0, Math.min(b, Math.max(0, media.duration_sec - s))));
    void pc("set_loop", true);
  };
  const seek = (t: number) => {
    if (!media) return;
    setPosition(t);
    void pc("seek", t);
  };
  const reposition = (t: number) => {
    if (!media) return;
    const start = Math.max(0, Math.min(t - loopSec / 2, Math.max(0, media.duration_sec - loopSec)));
    setBracketStart(start);
    setPosition(t);
    void pc("seek", t);
  };
  const moveBracket = (rawStart: number) => {
    if (!media) return;
    const start = Math.max(0, Math.min(rawStart, Math.max(0, media.duration_sec - loopSec)));
    setBracketStart(start);
    const end = Math.min(media.duration_sec, start + loopSec);
    if (position < start || position >= end) {
      setPosition(start);
      void pc("seek", start);
    }
  };
  const nudge = (dir: number) => {
    if (!media) return;
    const step = Math.max(1, loopSec / 5);
    const start = Math.max(0, Math.min(bracketStart + dir * step, Math.max(0, media.duration_sec - loopSec)));
    setBracketStart(start);
    setPosition(start);
    void pc("seek", start);
  };
  const togglePlay = () => {
    if (previewLoading) {
      wasPlayingRef.current = !wasPlayingRef.current;
      return;
    }
    wasPlayingRef.current = false;
    void pc(playing ? "pause" : "play");
  };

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
    setEtaSec(null);
    void pc("pause");
    try {
      const r = await api.cleanAudio(preset, strength / 100, settings);
      setResult(r);
      setView("done");
    } catch (e) {
      if (!cancelled.current) showError(e);
    } finally {
      setCleaning(false);
      setProgress(0);
      setEtaSec(null);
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
    if (!result || exporting || exportLockRef.current) return;
    exportLockRef.current = true;
    try {
      const dest = await api.pickSavePath(result.file_name, result.extension.replace(".", ""));
      if (!dest) return;
      setExporting(true);
      setExported(false);
      const t0 = performance.now();
      await api.exportSaveAs(result.output_path, dest);
      const elapsed = performance.now() - t0;
      if (elapsed < 220) {
        await new Promise((r) => window.setTimeout(r, 220 - elapsed));
      }
      setExporting(false);
      setExported(true);
      window.clearTimeout(exportTimer.current);
      exportTimer.current = window.setTimeout(() => setExported(false), 2000);
    } catch (e) {
      setExporting(false);
      showError(e);
    } finally {
      exportLockRef.current = false;
    }
  };
  const startDragFile = async () => {
    if (!result) return;
    isDraggingOutRef.current = true;
    window.clearTimeout(dragOutCooldownRef.current);
    try {
      const icon = dragIconRef.current ?? (await api.getDragIconPath());
      dragIconRef.current = icon;
      await api.startNativeDrag(result.output_path, icon);
    } catch (e) {
      showError(e);
    } finally {
      dragOutCooldownRef.current = window.setTimeout(() => {
        isDraggingOutRef.current = false;
      }, 350);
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
    if (cleaning) return;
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

  // keyboard shortcuts + hold-A/B peek
  const kb = useRef<(e: KeyboardEvent) => void>(() => {});
  kb.current = (e) => {
    const t = e.target as HTMLElement | null;
    if (
      t &&
      (t.tagName === "TEXTAREA" ||
        t.isContentEditable ||
        (t instanceof HTMLInputElement && t.type !== "range"))
    ) {
      return;
    }
    const mod = e.metaKey || e.ctrlKey;
    const key = e.key.toLowerCase();

    if (e.key === "Escape") {
      if (helpOpen) {
        e.preventDefault();
        setHelpOpen(false);
        return;
      }
      if (settingsOpen) {
        e.preventDefault();
        setSettingsOpen(false);
        return;
      }
      if (view === "done") {
        e.preventDefault();
        setView("workspace");
        return;
      }
    }

    if (!mod && e.key === "?") {
      e.preventDefault();
      setSettingsOpen(false);
      setHelpOpen((o) => !o);
      return;
    }

    if (helpOpen) return;

    if (mod && key === "o") {
      e.preventDefault();
      void openFile();
      return;
    }

    if (view === "done") {
      if (mod && key === "c") {
        e.preventDefault();
        void copyFile();
      } else if (mod && key === "s") {
        e.preventDefault();
        void exportAs();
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
      if (t?.tagName === "BUTTON" || (t instanceof HTMLInputElement && t.type === "range")) t.blur();
      togglePlay();
    } else if (key === "a") {
      if (!e.repeat && listenMode !== "original") {
        peekRef.current = { key: "a", prev: listenMode, at: performance.now() };
      }
      if (!e.repeat) changeListen("original");
    } else if (key === "b") {
      if (!e.repeat && listenMode !== "cleaned") {
        peekRef.current = { key: "b", prev: listenMode, at: performance.now() };
      }
      if (!e.repeat) changeListen("cleaned");
    } else if (e.key === "`") {
      changeListen(listenMode === "original" ? "cleaned" : "original");
    } else if (key === "1" || key === "2" || key === "3") {
      const idx = Number(key) - 1;
      if (PRESETS[idx]) onPreset(PRESETS[idx].id);
    } else if (key === "l") {
      const i = LOOPS.findIndex((l) => l.s === loopSec);
      changeLoop(LOOPS[(i + 1) % LOOPS.length].s);
    } else if (e.key === "ArrowLeft" && !(t instanceof HTMLInputElement && t.type === "range")) {
      e.preventDefault();
      nudge(-1);
    } else if (e.key === "ArrowRight" && !(t instanceof HTMLInputElement && t.type === "range")) {
      e.preventDefault();
      nudge(1);
    }
  };

  const kbUp = useRef<(e: KeyboardEvent) => void>(() => {});
  kbUp.current = (e) => {
    const pk = peekRef.current;
    if (!pk || e.key.toLowerCase() !== pk.key) return;
    peekRef.current = null;
    if (performance.now() - pk.at >= 260) {
      changeListen(pk.prev);
    }
  };

  useEffect(() => {
    const down = (e: KeyboardEvent) => kb.current(e);
    const up = (e: KeyboardEvent) => kbUp.current(e);
    const blur = () => {
      peekRef.current = null;
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, []);

  return (
    <div className="app">
      <TopBar
        fileName={view !== "drop" && media ? media.file_name : null}
        settingsOpen={settingsOpen}
        onToggleSettings={() => {
          setHelpOpen(false);
          setSettingsOpen((o) => !o);
        }}
        helpOpen={helpOpen}
        onToggleHelp={() => {
          setSettingsOpen(false);
          setHelpOpen((o) => !o);
        }}
      />
      <main className="main">
        {view === "drop" && <DropView dragHover={dragHover} onOpen={openFile} onSample={() => loadPath(null)} />}
        {view === "workspace" && media && (
          <WorkspaceView
            media={media}
            preset={preset}
            strength={strength}
            listenMode={listenMode}
            loopSec={loopSec}
            bracketStart={bracketStart}
            preview={preview}
            previewLoading={previewLoading}
            previewProgress={previewProgress}
            position={position}
            playing={playing}
            cleaning={cleaning}
            progress={progress}
            etaSec={etaSec}
            cachedPresets={cachedPresets}
            models={models}
            onPreset={onPreset}
            onStrength={changeStrength}
            onListenMode={changeListen}
            onLoop={changeLoop}
            onSeek={seek}
            onReposition={reposition}
            onMoveBracket={moveBracket}
            onNudge={nudge}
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
            exporting={exporting}
            exported={exported}
            onCopy={copyFile}
            onExport={exportAs}
            onStartDrag={startDragFile}
            onReveal={() => api.revealInFolder(result.output_path).catch(showError)}
            onBack={() => setView("workspace")}
            onAnother={another}
          />
        )}
        {dragHover && view !== "drop" && !cleaning && (
          <div className="drop-overlay" aria-hidden="true">
            <div className="drop-overlay-box">Release to open</div>
          </div>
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
      {helpOpen && <ShortcutSheet onClose={() => setHelpOpen(false)} />}
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
