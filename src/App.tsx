import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import TopBar from "./components/TopBar";
import DropView from "./components/DropView";
import WorkspaceView, { LOOPS, PRESETS, type WorkspaceBatchProps } from "./components/WorkspaceView";
import DoneView from "./components/DoneView";
import BatchDoneView from "./components/BatchDoneView";
import QueueSwitcher from "./components/QueueSwitcher";
import QueueSheet from "./components/QueueSheet";
import SettingsPopover from "./components/SettingsPopover";
import ShortcutSheet from "./components/ShortcutSheet";
import * as api from "./lib/tauri";
import { loadPref, savePref } from "./lib/platform";
import {
  dragOverlayLabel,
  emptyQueue,
  normPath,
  pathsEqual,
  pendingItems,
  queueReducer,
  type QueueItem,
} from "./lib/queue";
import type {
  CleanResult,
  ExportSettings,
  FillerModelStatus,
  HardwareStatus,
  ListenMode,
  MediaInfo,
  ModelStatus,
  Preset,
  PreviewResult,
  ScannedFile,
  ScanResult,
} from "./types";

type View = "drop" | "workspace" | "done";
type DoneKind = "single" | "batch";

interface BatchRunState {
  activeId: string;
  activePath: string;
  index: number;
  total: number;
  startedAt: number;
  loading: boolean;
  onlyIds: Set<string> | null;
}

const pctOf = (p: number) => (p <= 1 ? p * 100 : p);
const isPreset = (v: unknown): v is Preset => v === "isolate" || v === "enhance" || v === "rescue";
const isStrength = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 100;
const isLoopSec = (v: unknown): v is number => typeof v === "number" && LOOPS.some((l) => l.s === v);
const friendlyError = (e: unknown) => (e instanceof Error ? e.message : String(e));

function previewCacheKey(mediaPath: string, durationSec: number, preset: Preset, start: number, loop: number) {
  const clampedStart = Math.max(0, Math.min(start, Math.max(0, durationSec - 0.5)));
  const clampedDur = Math.min(
    Math.max(1, Math.min(60, Math.min(loop, durationSec))),
    Math.max(1, durationSec - clampedStart),
  );
  return `${mediaPath}|${preset}|${Math.round(clampedStart * 10)}|${Math.round(clampedDur * 10)}`;
}

export default function App() {
  const initPreset = useRef<Preset>(loadPref("preset", isPreset, "enhance"));
  const initStrength = useRef<number>(Math.round(loadPref("strength", isStrength, 100)));

  const [view, setView] = useState<View>("drop");
  const [doneKind, setDoneKind] = useState<DoneKind>("single");
  const [media, setMedia] = useState<MediaInfo | null>(null);
  const [preset, setPreset] = useState<Preset>(initPreset.current);
  const [strength, setStrength] = useState<number>(initStrength.current);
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
  const [fillerModel, setFillerModel] = useState<FillerModelStatus | null>(null);
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [cudaBusy, setCudaBusy] = useState(false);
  const [cudaStage, setCudaStage] = useState<string | null>(null);
  const [cudaProgress, setCudaProgress] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [dragHover, setDragHover] = useState(false);
  const [dragLabel, setDragLabel] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [batchRun, setBatchRun] = useState<BatchRunState | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [cacheVer, setCacheVer] = useState(0);

  const [queue, dispatch] = useReducer(
    queueReducer,
    { preset: initPreset.current, strength: initStrength.current },
    emptyQueue,
  );
  const isBatch = queue.items.length >= 2;
  const activeBatch = isBatch || batchRun !== null;
  const selectedItem = useMemo<QueueItem | null>(
    () => queue.items.find((i) => i.id === queue.selectedId) ?? queue.items[0] ?? null,
    [queue.items, queue.selectedId],
  );

  const toastTimer = useRef<number | undefined>(undefined);
  const copyTimer = useRef<number | undefined>(undefined);
  const exportTimer = useRef<number | undefined>(undefined);
  const switchTimerRef = useRef<number | undefined>(undefined);
  const switchSeqRef = useRef(0);
  const previewSeq = useRef(0);
  const cancelled = useRef(false);
  const cleaningRef = useRef(false);
  cleaningRef.current = cleaning;
  const cudaBusyRef = useRef(false);
  cudaBusyRef.current = cudaBusy;
  const cudaOpActiveRef = useRef(false);
  const cleanJobSeqRef = useRef(0);
  const activeCleanJobIdRef = useRef<number | null>(null);
  const playingRef = useRef(false);
  playingRef.current = playing;
  const mediaRef = useRef<MediaInfo | null>(media);
  mediaRef.current = media;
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
  const touchCacheKey = useCallback((key: string, insert: boolean) => {
    const cache = cachedKeysRef.current;
    const had = cache.has(key);
    if (!had && !insert) return;
    if (had) cache.delete(key);
    cache.add(key);
    while (cache.size > 12) {
      const oldest = cache.values().next().value;
      if (oldest === undefined) break;
      cache.delete(oldest);
    }
    if (!had) setCacheVer((v) => v + 1);
  }, []);
  const prevPresetRef = useRef<Preset>(preset);
  const dragIconRef = useRef<string | null>(null);
  const peekRef = useRef<{ key: string; prev: ListenMode; at: number } | null>(null);
  const queueRef = useRef(queue);
  queueRef.current = queue;
  const batchRunRef = useRef<BatchRunState | null>(batchRun);
  batchRunRef.current = batchRun;
  const runRef = useRef<{ cancel: boolean; skip: boolean; attempted: Set<string> }>({
    cancel: false,
    skip: false,
    attempted: new Set(),
  });
  const batchStatsRef = useRef({ completedAudioSec: 0, completedWallSec: 0 });
  const lastRunRef = useRef<{ ids: string[]; elapsedMs: number }>({ ids: [], elapsedMs: 0 });
  const loadedPathRef = useRef<string | null>(null);

  // Self-drop protection set across both single-file and batch outputs
  const outputPathsRef = useRef<Set<string>>(new Set());
  {
    const nextOutputs = new Set<string>();
    if (result) nextOutputs.add(normPath(result.output_path));
    for (const item of queue.items) {
      if (item.result) nextOutputs.add(normPath(item.result.output_path));
    }
    outputPathsRef.current = nextOutputs;
  }

  const showToast = useCallback((msg: string, ms = 4000) => {
    setToast(msg);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), ms);
  }, []);

  const showError = useCallback(
    (e: unknown) => {
      showToast(friendlyError(e), 4000);
    },
    [showToast],
  );

  const announce = useCallback((text: string) => {
    setAnnouncement("");
    window.requestAnimationFrame(() => setAnnouncement(text));
  }, []);

  // initial data + events
  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {});
    api.getModelsStatus().then(setModels).catch(() => {});
    api.getFillerModelStatus().then(setFillerModel).catch(() => {});
    api.getHardwareStatus().then(setHardware).catch(() => {});
    api
      .getDragIconPath()
      .then((p) => {
        dragIconRef.current = p;
      })
      .catch(() => {});
    const unsubs: Promise<() => void>[] = [
      api.onCleanProgress((e) => {
        if (!cleaningRef.current) return;
        const activeJobId = activeCleanJobIdRef.current;
        if (activeJobId === null || e.job_id !== activeJobId) return;
        const br = batchRunRef.current;
        if (br) {
          if (!pathsEqual(e.source_path, br.activePath)) return;
          const pct = pctOf(e.progress);
          setProgress(pct);
          const { completedAudioSec, completedWallSec } = batchStatsRef.current;
          if (completedWallSec > 0.1 && completedAudioSec > 0) {
            const rtFactor = completedAudioSec / completedWallSec;
            const items = queueRef.current.items;
            const activeItem = items.find((i) => i.id === br.activeId);
            const activeDur = activeItem?.durationSec ?? mediaRef.current?.duration_sec ?? 0;
            const remCurrent = activeDur * Math.max(0, 1 - pct / 100);
            const remQueued = pendingItems(items)
              .filter((i) => !runRef.current.attempted.has(i.id) && (!br.onlyIds || br.onlyIds.has(i.id)))
              .reduce((sum, i) => sum + (i.durationSec ?? 0), 0);
            const totalRem = remCurrent + remQueued;
            setEtaSec(totalRem > 0 ? totalRem / rtFactor : null);
          } else {
            setEtaSec(null);
          }
          return;
        }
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
      api.onFillerModelDownloadProgress((e) =>
        setFillerModel((fm) => (fm ? { ...fm, downloading: true, progress: e.progress } : fm)),
      ),
      api.onCudaDownloadProgress((e) => {
        if (!cudaOpActiveRef.current) return;
        setCudaBusy(true);
        setCudaStage(e.stage);
        setCudaProgress(Math.max(0, Math.min(1, e.progress)));
      }),
      api.onPlaybackPosition((e) => {
        setPosition(e.position_sec);
        setPlaying(e.playing);
      }),
      api.onQueueProbe((e) => {
        dispatch({
          type: "probe",
          path: e.path,
          durationSec: e.duration_sec ?? undefined,
          isVideo: e.is_video,
          error: e.error ?? undefined,
        });
      }),
    ];
    return () => {
      unsubs.forEach((u) => u.then((f) => f()));
      window.clearTimeout(switchTimerRef.current);
      window.clearTimeout(toastTimer.current);
      window.clearTimeout(copyTimer.current);
      window.clearTimeout(exportTimer.current);
      window.clearTimeout(dragOutCooldownRef.current);
    };
  }, []);

  const loopSecRef = useRef(loopSec);
  loopSecRef.current = loopSec;

  const loadPath = useCallback(
    async (
      path: string | null,
      opts?: { forBatch?: boolean; batchSwitchItemId?: string; syncSingleQueue?: boolean },
    ): Promise<MediaInfo | null> => {
      try {
        const info = path ? await api.loadMedia(path) : await api.loadSampleClip();
        const start = Math.max(
          0,
          Math.min(info.first_speech_sec || 0, Math.max(0, info.duration_sec - loopSecRef.current)),
        );
        // O1: keep cachedKeysRef across clip switches (keys include media.path; Rust retains LRU cache)
        loadedPathRef.current = info.path;
        wasPlayingRef.current = false;
        setMedia(info);
        setBracketStart(start);
        setPosition(start);
        setPreview(null);
        const key = previewCacheKey(info.path, info.duration_sec, presetRef.current, start, loopSecRef.current);
        const likelyCached = cachedKeysRef.current.has(key);
        setPreviewLoading(!opts?.forBatch && !likelyCached);
        if (!opts?.forBatch) {
          setResult(null);
          setView("workspace");
        }
        setPlaying(false);
        if (opts?.syncSingleQueue) {
          const sf: ScannedFile = {
            path: info.path,
            file_name: info.file_name,
            extension: info.extension,
            size_bytes: 0,
          };
          dispatch({
            type: "replace",
            files: [sf],
            base: { preset: presetRef.current, strength: strengthRef.current },
          });
        }
        dispatch({
          type: "probe",
          path: info.path,
          durationSec: info.duration_sec,
          isVideo: info.is_video,
        });
        return info;
      } catch (e) {
        const msg = friendlyError(e);
        if (msg === "Superseded by newer file load") return null;
        if (opts?.forBatch) {
          throw e;
        }
        if (opts?.batchSwitchItemId) {
          dispatch({
            type: "status",
            id: opts.batchSwitchItemId,
            status: "failed",
            error: msg,
            unreadable: msg,
          });
          showError("Can't open this file");
          return null;
        }
        showError(e);
        return null;
      }
    },
    [showError],
  );

  const toastSkips = useCallback(
    (r: ScanResult, dupeOnlyCount = 0) => {
      const parts: string[] = [];
      if (r.skipped_raw > 0) {
        parts.push(
          `Skipped ${r.skipped_raw} RAW ${r.skipped_raw === 1 ? "clip" : "clips"} (BRAW/R3D) — export a WAV or proxy first`,
        );
      }
      if (r.skipped_cleaned > 0) {
        parts.push(`Skipped ${r.skipped_cleaned} already-cleaned ${r.skipped_cleaned === 1 ? "file" : "files"}`);
      }
      if (r.truncated) {
        parts.push("Added the first 500 files");
      }
      if (r.files.length === 0) {
        if (parts.length === 0) parts.push("No audio or video files found");
      } else if (dupeOnlyCount > 0) {
        parts.push(`${dupeOnlyCount} already in queue`);
      }
      if (parts.length > 0) {
        showToast(parts.join(" · "), 4000);
      }
    },
    [showToast],
  );

  const ingest = useCallback(
    async (paths: string[], intent: "auto" | "append") => {
      const filtered = paths.filter((p) => !outputPathsRef.current.has(normPath(p)));
      if (!filtered.length) return;

      const scanT = window.setTimeout(() => setScanning(true), 150);
      let r: ScanResult;
      try {
        r = await api.scanMediaPaths(filtered);
      } catch (e) {
        showError(e);
        return;
      } finally {
        window.clearTimeout(scanT);
        setScanning(false);
      }

      if (!r.files.length) {
        toastSkips(r);
        return;
      }

      const qLen = queueRef.current.items.length;
      const droppedSingleFile =
        filtered.length === 1 && r.files.length === 1 && pathsEqual(filtered[0], r.files[0].path);
      const replace =
        intent === "auto" && (qLen === 0 || (qLen === 1 && droppedSingleFile && !batchRunRef.current));

      if (replace && r.files.length === 1) {
        toastSkips(r);
        switchSeqRef.current++;
        window.clearTimeout(switchTimerRef.current);
        setSwitching(false);
        setSheetOpen(false);
        void api.probeMediaPaths([], true);
        dispatch({
          type: "replace",
          files: r.files,
          base: { preset: presetRef.current, strength: strengthRef.current },
        });
        await loadPath(r.files[0].path);
        return;
      }

      if (replace) {
        toastSkips(r);
        switchSeqRef.current++;
        window.clearTimeout(switchTimerRef.current);
        setSwitching(false);
        setSheetOpen(false);
        dispatch({
          type: "replace",
          files: r.files,
          base: { preset: presetRef.current, strength: strengthRef.current },
        });
        void api.probeMediaPaths(
          r.files.map((f) => f.path),
          true,
        );
        announce(`Added ${r.files.length} clips`);
        await loadPath(r.files[0].path);
        return;
      }

      // Append mode (single + multi/folder, batch + anything, mid-run drop, or sheet Add)
      const existing = new Set(queueRef.current.items.map((i) => normPath(i.path)));
      const newFiles = r.files.filter((f) => !existing.has(normPath(f.path)));
      const dupeCount = r.files.length - newFiles.length;
      toastSkips(r, newFiles.length === 0 ? dupeCount : 0);
      if (!newFiles.length) return;

      dispatch({ type: "append", files: newFiles });
      void api.probeMediaPaths(
        newFiles.map((f) => f.path),
        false,
      );
      announce(`Added ${newFiles.length} ${newFiles.length === 1 ? "clip" : "clips"}`);
      if (!batchRunRef.current && stateRef.current.view === "done") {
        setView("workspace");
      }
      // If queue was empty (e.g. sheet append somehow) load first
      if (qLen === 0) {
        await loadPath(newFiles[0].path);
      }
    },
    [announce, loadPath, showError, toastSkips],
  );

  const stateRef = useRef({ view, cleaning, ingest });
  stateRef.current = { view, cleaning, ingest };

  // native drag & drop (ignoring self-drops when dragging finished files out of DoneView / BatchDoneView)
  useEffect(() => {
    const un = api.onFileDrop((e) => {
      if (isDraggingOutRef.current) {
        setDragHover(false);
        setDragLabel(null);
        return;
      }
      if (e.type === "enter") {
        setDragLabel(
          dragOverlayLabel(e.paths, queueRef.current.items.length, Boolean(batchRunRef.current), api.MEDIA_EXTENSIONS),
        );
        setDragHover(true);
      } else if (e.type === "over") {
        setDragHover(true);
      } else if (e.type === "leave") {
        setDragHover(false);
        setDragLabel(null);
      } else {
        setDragHover(false);
        setDragLabel(null);
        const paths = e.paths ?? [];
        if (!paths.length) return;
        // Block drops during a single-file clean; allow drops during a batch run (appends to queue)
        if (stateRef.current.cleaning && !batchRunRef.current) return;
        void stateRef.current.ingest(paths, "auto");
      }
    });
    return () => {
      un.then((f) => f());
    };
  }, []);

  // preview render (instant on cached A/B/C preset switches & revisited clips; pause + loading indicator on misses)
  useEffect(() => {
    if (batchRunRef.current || switching) return;
    if (!media || view !== "workspace") return;
    const cacheKey = previewCacheKey(media.path, media.duration_sec, preset, bracketStart, loopSec);
    const likelyCached = cachedKeysRef.current.has(cacheKey);
    if (cudaBusy && !likelyCached) return;
    const seq = ++previewSeq.current;
    const presetChanged = prevPresetRef.current !== preset;
    prevPresetRef.current = preset;

    let spinnerTimer: number | undefined;
    if (likelyCached) {
      // Cache hit swaps live in ~2ms; only show spinner if Rust evicted it and actually re-renders
      setPreviewLoading(false);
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
        if (seq !== previewSeq.current || batchRunRef.current) return;
        window.clearTimeout(spinnerTimer);
        touchCacheKey(cacheKey, true);
        setPreview(r);
        setPreviewProgress(0);
        setPreviewLoading(false);
        await api.playbackControl("set_loop", true).catch(() => {});
        if (seq !== previewSeq.current || batchRunRef.current) return;
        await api.playbackControl("set_strength", strengthRef.current / 100).catch(() => {});
        if (seq !== previewSeq.current || batchRunRef.current) return;
        const s = await api.playbackControl("set_mode", listenModeRef.current).catch(() => null);
        if (seq !== previewSeq.current || batchRunRef.current) return;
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
        const msg = friendlyError(e);
        if (msg !== "Cancelled") showError(e);
      }
    }, delayMs);
    return () => {
      window.clearTimeout(t);
      window.clearTimeout(spinnerTimer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [media, preset, bracketStart, loopSec, view, switching, cudaBusy]);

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

  const syncControlsToItem = useCallback(
    (item: QueueItem) => {
      setPreset(item.preset);
      setStrength(item.strength);
      strengthPendingRef.current = item.strength;
      void flushStrengthIpc();
      if (item.preset !== "isolate" && listenModeRef.current === "noise") {
        setListenMode("cleaned");
        void pc("set_mode", "cleaned");
      }
    },
    [flushStrengthIpc, pc],
  );

  const selectItem = useCallback(
    (id: string) => {
      if (batchRunRef.current) return;
      const item = queueRef.current.items.find((i) => i.id === id);
      if (!item) return;
      const wasDone = stateRef.current.view === "done";
      if (wasDone) setView("workspace");
      if (id === queueRef.current.selectedId && mediaRef.current && pathsEqual(mediaRef.current.path, item.path)) {
        return;
      }

      const seq = ++switchSeqRef.current;
      dispatch({ type: "select", id });
      syncControlsToItem(item);
      setSwitching(true);
      window.clearTimeout(switchTimerRef.current);

      switchTimerRef.current = window.setTimeout(async () => {
        switchTimerRef.current = undefined;
        const prevLoadedPath = loadedPathRef.current;
        const info = await loadPath(item.path, { batchSwitchItemId: item.id });
        if (seq !== switchSeqRef.current) return;
        setSwitching(false);
        if (!info && prevLoadedPath && !pathsEqual(prevLoadedPath, item.path)) {
          // Keep the previous selection and waveform when the target clip fails to open
          const prevItem = queueRef.current.items.find((i) => pathsEqual(i.path, prevLoadedPath));
          if (prevItem) {
            dispatch({ type: "select", id: prevItem.id });
            syncControlsToItem(prevItem);
          }
        }
      }, 140);
    },
    [loadPath, syncControlsToItem],
  );

  const stepClip = useCallback(
    (delta: number) => {
      if (batchRunRef.current) return;
      const items = queueRef.current.items;
      if (items.length < 2) return;
      const idx = Math.max(0, items.findIndex((i) => i.id === queueRef.current.selectedId));
      const next = items[idx + delta];
      if (next) selectItem(next.id);
    },
    [selectItem],
  );

  const onPreset = (p: Preset) => {
    if (batchRunRef.current) return;
    setPreset(p);
    if (isBatch && selectedItem) {
      dispatch({ type: "edit", id: selectedItem.id, preset: p });
      if (!selectedItem.custom) savePref("preset", p);
    } else {
      savePref("preset", p);
    }
    if (p !== "isolate" && listenModeRef.current === "noise") changeListen("cleaned");
  };

  const changeListen = (m: ListenMode) => {
    setListenMode(m);
    void pc("set_mode", m);
  };

  const changeStrength = (s: number) => {
    if (batchRunRef.current) return;
    const clamped = Math.max(0, Math.min(100, Math.round(s)));
    setStrength(clamped);
    if (isBatch && selectedItem) {
      dispatch({ type: "edit", id: selectedItem.id, strength: clamped });
      if (!selectedItem.custom) savePref("strength", clamped);
    } else {
      savePref("strength", clamped);
    }
    strengthPendingRef.current = clamped;
    void flushStrengthIpc();
  };

  const unlinkSelected = () => {
    if (!selectedItem || batchRunRef.current) return;
    dispatch({ type: "unlink", id: selectedItem.id });
  };

  const relinkItem = (id: string) => {
    if (batchRunRef.current) return;
    dispatch({ type: "relink", id });
    if (id === queueRef.current.selectedId) {
      const b = queueRef.current.base;
      setPreset(b.preset);
      setStrength(b.strength);
      strengthPendingRef.current = b.strength;
      void flushStrengthIpc();
      if (b.preset !== "isolate" && listenModeRef.current === "noise") changeListen("cleaned");
    }
  };

  const applyToAll = (id: string) => {
    if (batchRunRef.current) return;
    const target = queueRef.current.items.find((i) => i.id === id);
    if (!target) return;
    dispatch({ type: "applyToAll", id });
    savePref("preset", target.preset);
    savePref("strength", target.strength);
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
    if (batchRunRef.current) return;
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

  const downloadFiller = async () => {
    setFillerModel((fm) => (fm ? { ...fm, downloading: true, progress: 0 } : fm));
    try {
      const fm = await api.downloadFillerModel();
      setFillerModel(fm);
    } catch (e) {
      setFillerModel((fm) => (fm ? { ...fm, downloading: false } : fm));
      showError(e);
    }
  };

  const installCuda = async () => {
    if (cudaBusy || cleaning || previewLoading) return;
    cudaOpActiveRef.current = true;
    setCudaBusy(true);
    setCudaStage("downloading");
    setCudaProgress(0);
    try {
      const hw = await api.installCudaAccelerator();
      setHardware(hw);
      showToast(hw.cuda_active ? "NVIDIA CUDA enabled" : "NVIDIA CUDA installed", 3000);
    } catch (e) {
      if (friendlyError(e) === "Download cancelled") {
        showToast("NVIDIA CUDA install cancelled", 2500);
      } else {
        showError(e);
      }
    } finally {
      cudaOpActiveRef.current = false;
      setCudaBusy(false);
      setCudaStage(null);
      setCudaProgress(0);
    }
  };

  const cancelCuda = () => {
    api.cancelCudaInstall().catch(() => {});
  };

  const removeCuda = async () => {
    if (cudaBusy || cleaning || previewLoading) return;
    cudaOpActiveRef.current = true;
    setCudaBusy(true);
    setCudaStage("removing");
    setCudaProgress(0);
    try {
      const hw = await api.removeCudaAccelerator();
      setHardware(hw);
      showToast("NVIDIA CUDA removed", 3000);
    } catch (e) {
      showError(e);
    } finally {
      cudaOpActiveRef.current = false;
      setCudaBusy(false);
      setCudaStage(null);
      setCudaProgress(0);
    }
  };

  const clean = async () => {
    if (!media || !settings || cleaning) return;
    if (cudaBusyRef.current) {
      showToast("Wait for NVIDIA CUDA update to finish", 3000);
      return;
    }
    const m = models.find((x) => x.preset === preset);
    if (m && !m.installed) {
      showError("Download this model first");
      return;
    }
    if (settings.remove_fillers && fillerModel && !fillerModel.installed) {
      showError("Download Filler Detector first in Settings");
      return;
    }
    const singleId = queueRef.current.items.length === 1 ? queueRef.current.items[0].id : null;
    const jobId = ++cleanJobSeqRef.current;
    activeCleanJobIdRef.current = jobId;
    cancelled.current = false;
    cleaningRef.current = true;
    setCleaning(true);
    setProgress(0);
    setEtaSec(null);
    if (singleId) {
      dispatch({ type: "status", id: singleId, status: "processing" });
    }
    void pc("pause");
    try {
      const r = await api.cleanAudio(preset, strength / 100, settings, undefined, jobId);
      setResult(r);
      if (singleId) {
        dispatch({ type: "status", id: singleId, status: "done", result: r });
      }
      setDoneKind("single");
      setView("done");
    } catch (e) {
      if (singleId) {
        dispatch({
          type: "status",
          id: singleId,
          status: cancelled.current ? "cancelled" : "failed",
          error: cancelled.current ? undefined : friendlyError(e),
        });
      }
      if (!cancelled.current) showError(e);
    } finally {
      if (activeCleanJobIdRef.current === jobId) activeCleanJobIdRef.current = null;
      cleaningRef.current = false;
      setCleaning(false);
      setProgress(0);
      setEtaSec(null);
    }
  };

  const cancel = () => {
    cancelled.current = true;
    api.cancelActiveJob().catch(showError);
  };

  const cleanAll = async (opts?: { onlyIds?: string[]; mergeLastRun?: boolean }) => {
    if (!settings || batchRunRef.current) return;
    if (cudaBusyRef.current) {
      showToast("Wait for NVIDIA CUDA update to finish", 3000);
      return;
    }
    const onlySet = opts?.onlyIds ? new Set(opts.onlyIds) : null;
    const todo = pendingItems(queueRef.current.items).filter((i) => !onlySet || onlySet.has(i.id));
    if (todo.length === 0) {
      setDoneKind("batch");
      setView("done");
      return;
    }

    const missing = [...new Set(todo.map((i) => i.preset))].filter((p) =>
      models.some((m) => m.preset === p && !m.installed),
    );
    if (missing.length) {
      const p = missing[0];
      const label = PRESETS.find((x) => x.id === p)?.label ?? p;
      const cnt = todo.filter((i) => i.preset === p).length;
      showError(`Download ${label} first · used by ${cnt} ${cnt === 1 ? "clip" : "clips"}`);
      return;
    }
    if (settings.remove_fillers && fillerModel && !fillerModel.installed) {
      showError("Download Filler Detector first in Settings");
      return;
    }

    switchSeqRef.current++;
    window.clearTimeout(switchTimerRef.current);
    setSwitching(false);
    runRef.current = { cancel: false, skip: false, attempted: new Set() };
    batchStatsRef.current = { completedAudioSec: 0, completedWallSec: 0 };
    const runStart = performance.now();
    void pc("pause");
    cleaningRef.current = true;
    setCleaning(true);

    let okThisRun = 0;

    for (;;) {
      const r = runRef.current;
      if (r.cancel) break;
      const nextTodo = pendingItems(queueRef.current.items).filter(
        (i) => !r.attempted.has(i.id) && (!onlySet || onlySet.has(i.id)),
      );
      const item = nextTodo[0];
      if (!item) break;

      r.attempted.add(item.id);
      r.skip = false;
      const attemptedCount = r.attempted.size;
      const total = attemptedCount + nextTodo.length - 1;

      const brLoading: BatchRunState = {
        activeId: item.id,
        activePath: item.path,
        index: attemptedCount,
        total,
        startedAt: runStart,
        loading: true,
        onlyIds: onlySet,
      };
      batchRunRef.current = brLoading;
      setBatchRun(brLoading);

      dispatch({ type: "select", id: item.id });
      dispatch({ type: "status", id: item.id, status: "loading" });
      setPreset(item.preset);
      setStrength(item.strength);
      setProgress(0);
      setEtaSec(null);
      announce(`Cleaning clip ${attemptedCount} of ${total}, ${item.fileName}`);

      try {
        if (!mediaRef.current || !pathsEqual(mediaRef.current.path, item.path)) {
          await loadPath(item.path, { forBatch: true });
        }
        if (r.cancel) {
          dispatch({ type: "status", id: item.id, status: "cancelled" });
          break;
        }
        if (r.skip) {
          dispatch({ type: "status", id: item.id, status: "skipped" });
          continue;
        }

        const brProc: BatchRunState = { ...brLoading, loading: false };
        batchRunRef.current = brProc;
        setBatchRun(brProc);
        dispatch({ type: "status", id: item.id, status: "processing" });

        const jobId = ++cleanJobSeqRef.current;
        activeCleanJobIdRef.current = jobId;
        const res = await api.cleanAudio(item.preset, item.strength / 100, settings, item.path, jobId);
        if (activeCleanJobIdRef.current === jobId) activeCleanJobIdRef.current = null;
        dispatch({ type: "status", id: item.id, status: "done", result: res });
        okThisRun++;
        batchStatsRef.current.completedAudioSec += res.duration_sec;
        batchStatsRef.current.completedWallSec += res.elapsed_ms / 1000;
        announce(`Cleaned ${attemptedCount} of ${total}`);
      } catch (e) {
        activeCleanJobIdRef.current = null;
        if (r.cancel) {
          dispatch({ type: "status", id: item.id, status: "cancelled" });
          break;
        }
        if (r.skip) {
          dispatch({ type: "status", id: item.id, status: "skipped" });
          continue;
        }
        dispatch({ type: "status", id: item.id, status: "failed", error: friendlyError(e) });
      }
    }

    const run = runRef.current;
    activeCleanJobIdRef.current = null;
    batchRunRef.current = null;
    cleaningRef.current = false;
    setBatchRun(null);
    setCleaning(false);
    setProgress(0);
    setEtaSec(null);
    if (queueRef.current.items.length < 2) {
      setSheetOpen(false);
    }

    const elapsedMs = performance.now() - runStart;
    if (opts?.mergeLastRun) {
      const merged = new Set([...lastRunRef.current.ids, ...run.attempted]);
      lastRunRef.current = {
        ids: queueRef.current.items.filter((i) => merged.has(i.id)).map((i) => i.id),
        elapsedMs,
      };
    } else {
      lastRunRef.current = {
        ids: queueRef.current.items.filter((i) => run.attempted.has(i.id)).map((i) => i.id),
        elapsedMs,
      };
    }

    if (run.cancel) {
      showToast(`Stopped · ${okThisRun} of ${run.attempted.size} cleaned`);
    } else if (okThisRun > 0) {
      const failedCount = queueRef.current.items.filter(
        (i) => run.attempted.has(i.id) && i.status === "failed",
      ).length;
      announce(
        failedCount > 0
          ? `Cleaned ${okThisRun} of ${run.attempted.size}, ${failedCount} failed`
          : `Cleaned ${okThisRun} of ${run.attempted.size}`,
      );
      setSheetOpen(false);
      setDoneKind("batch");
      setView("done");
    } else {
      showError("None of the clips could be cleaned");
    }
  };

  const skipActive = () => {
    runRef.current.skip = true;
    api.cancelActiveJob().catch(() => {});
  };

  const cancelBatch = () => {
    runRef.current.cancel = true;
    api.cancelActiveJob().catch(() => {});
  };

  const copyFile = async () => {
    if (!result) return;
    try {
      await api.copyFileToClipboard(result.output_path);
      setCopied(true);
      window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), 1500);
    } catch (e) {
      showError(e);
    }
  };

  const batchDoneItems = useMemo(() => {
    const idSet = new Set(lastRunRef.current.ids);
    const fromRun = queue.items.filter((i) => idSet.has(i.id));
    if (fromRun.length > 0) return fromRun;
    return queue.items.filter((i) => (i.status === "done" && i.result) || i.status === "failed");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queue.items, view, doneKind]);

  const copyAllFiles = async () => {
    const paths = batchDoneItems.filter((i) => i.status === "done" && i.result).map((i) => i.result!.output_path);
    if (!paths.length) return;
    try {
      await api.copyFilesToClipboard(paths);
      setCopied(true);
      window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), 1500);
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

  const saveAllTo = async () => {
    const paths = batchDoneItems.filter((i) => i.status === "done" && i.result).map((i) => i.result!.output_path);
    if (!paths.length || exporting || exportLockRef.current) return;
    exportLockRef.current = true;
    try {
      const dest = await api.pickFolder("Save cleaned files to…");
      if (!dest) return;
      setExporting(true);
      setExported(false);
      const t0 = performance.now();
      await api.exportFilesToFolder(paths, dest);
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

  const startDragFiles = async (paths: string[]) => {
    if (!paths.length) return;
    isDraggingOutRef.current = true;
    window.clearTimeout(dragOutCooldownRef.current);
    try {
      const icon = dragIconRef.current ?? (await api.getDragIconPath());
      dragIconRef.current = icon;
      await api.startNativeDrag(paths, icon);
    } catch (e) {
      showError(e);
    } finally {
      dragOutCooldownRef.current = window.setTimeout(() => {
        isDraggingOutRef.current = false;
      }, 350);
    }
  };

  const startDragFile = async () => {
    if (!result) return;
    await startDragFiles([result.output_path]);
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
      showToast("Diagnostics copied", 2000);
    } catch (e) {
      showError(e);
    }
  };

  const openFile = async () => {
    if (cleaning && !batchRunRef.current) return;
    try {
      const paths = await api.pickMediaFiles();
      if (paths.length) await ingest(paths, "auto");
    } catch (e) {
      showError(e);
    }
  };

  const addFilesToQueue = async () => {
    try {
      const paths = await api.pickMediaFiles();
      if (paths.length) await ingest(paths, "append");
    } catch (e) {
      showError(e);
    }
  };

  const addFolderToQueue = async () => {
    try {
      const dir = await api.pickFolder("Add folder to queue");
      if (dir) await ingest([dir], "append");
    } catch (e) {
      showError(e);
    }
  };

  const another = () => {
    void pc("pause");
    switchSeqRef.current++;
    window.clearTimeout(switchTimerRef.current);
    setSwitching(false);
    setSheetOpen(false);
    void api.probeMediaPaths([], true);
    dispatch({ type: "removeAll" });
    lastRunRef.current = { ids: [], elapsedMs: 0 };
    loadedPathRef.current = null;
    setMedia(null);
    setPreview(null);
    setResult(null);
    setView("drop");
  };

  const removeItem = (id: string) => {
    if (batchRunRef.current?.activeId === id) return;
    const items = queueRef.current.items;
    const idx = items.findIndex((i) => i.id === id);
    if (idx === -1) return;
    const remaining = items.filter((i) => i.id !== id);
    const removingSelected = queueRef.current.selectedId === id;

    dispatch({ type: "remove", id });

    if (remaining.length === 0) {
      another();
      return;
    }
    if (remaining.length === 1 && !batchRunRef.current) {
      setSheetOpen(false);
      if (stateRef.current.view === "done") setView("workspace");
    }
    if (removingSelected && !batchRunRef.current) {
      const next = remaining[idx] ?? remaining[idx - 1];
      if (next) {
        syncControlsToItem(next);
        if (!mediaRef.current || !pathsEqual(mediaRef.current.path, next.path)) {
          void loadPath(next.path, { batchSwitchItemId: next.id });
        }
      }
    }
  };

  const retryFailed = (ids?: string[]) => {
    const targetIds = ids ?? batchDoneItems.filter((i) => i.status === "failed").map((i) => i.id);
    if (!targetIds.length) return;
    dispatch({ type: "requeue", ids: targetIds });
    setView("workspace");
    void cleanAll({ onlyIds: targetIds, mergeLastRun: true });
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
      if (sheetOpen) {
        e.preventDefault();
        setSheetOpen(false);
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
      setSheetOpen(false);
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
        if (doneKind === "batch") void copyAllFiles();
        else void copyFile();
      } else if (mod && key === "s") {
        e.preventDefault();
        if (doneKind === "batch") void saveAllTo();
        else void exportAs();
      }
      return;
    }

    if (view !== "workspace") return;

    if (mod && e.key === "Enter") {
      e.preventDefault();
      if (activeBatch) {
        if (batchRunRef.current) cancelBatch();
        else void cleanAll();
      } else {
        if (cleaning) cancel();
        else void clean();
      }
      return;
    }

    if (mod && e.shiftKey && key === "a" && isBatch && !batchRunRef.current && selectedItem?.custom) {
      e.preventDefault();
      applyToAll(selectedItem.id);
      return;
    }

    if (mod) return;

    if (key === "q" && activeBatch) {
      e.preventDefault();
      setSettingsOpen(false);
      setHelpOpen(false);
      setSheetOpen((o) => !o);
      return;
    }

    // While queue sheet is open or a batch is running, workspace transport/preset keys are inert
    if (sheetOpen || batchRunRef.current) return;

    if (isBatch && (e.key === "[" || e.key === "]")) {
      e.preventDefault();
      stepClip(e.key === "[" ? -1 : 1);
      return;
    }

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

  const workspaceBatch: WorkspaceBatchProps | undefined = activeBatch
    ? {
        total: queue.items.length,
        pendingCount: pendingItems(queue.items).length,
        selectedCustom: Boolean(selectedItem?.custom),
        running: batchRun ? { index: batchRun.index, total: batchRun.total, loading: batchRun.loading } : null,
        onUnlink: unlinkSelected,
        onApplyAll: () => {
          if (selectedItem) applyToAll(selectedItem.id);
        },
        onSkip: skipActive,
        switching,
      }
    : undefined;

  const switcherRunning = batchRun ? { activeId: batchRun.activeId, progress } : null;

  return (
    <div className="app">
      <TopBar
        fileName={view !== "drop" && media ? media.file_name : null}
        center={
          activeBatch && view !== "drop" && selectedItem ? (
            <QueueSwitcher
              items={queue.items}
              selectedId={selectedItem.id}
              running={switcherRunning}
              sheetOpen={sheetOpen}
              onPrev={() => stepClip(-1)}
              onNext={() => stepClip(1)}
              onToggleSheet={() => {
                setSettingsOpen(false);
                setHelpOpen(false);
                setSheetOpen((o) => !o);
              }}
            />
          ) : undefined
        }
        settingsOpen={settingsOpen}
        onToggleSettings={() => {
          setHelpOpen(false);
          setSheetOpen(false);
          setSettingsOpen((o) => !o);
        }}
        helpOpen={helpOpen}
        onToggleHelp={() => {
          setSettingsOpen(false);
          setSheetOpen(false);
          setHelpOpen((o) => !o);
        }}
      />
      <main className="main">
        {view === "drop" && (
          <DropView
            dragHover={dragHover}
            dragLabel={dragLabel}
            scanning={scanning}
            onOpen={openFile}
            onSample={() => loadPath(null, { syncSingleQueue: true })}
          />
        )}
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
            batch={workspaceBatch}
            onPreset={onPreset}
            onStrength={changeStrength}
            onListenMode={changeListen}
            onLoop={changeLoop}
            onSeek={seek}
            onReposition={reposition}
            onMoveBracket={moveBracket}
            onNudge={nudge}
            onTogglePlay={togglePlay}
            onClean={activeBatch ? () => void cleanAll() : clean}
            onCancel={activeBatch ? cancelBatch : cancel}
            onDownload={download}
          />
        )}
        {view === "done" && doneKind === "single" && result && (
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
        {view === "done" && doneKind === "batch" && (
          <BatchDoneView
            items={batchDoneItems}
            elapsedMs={lastRunRef.current.elapsedMs}
            copied={copied}
            saving={exporting}
            saved={exported}
            onCopyAll={copyAllFiles}
            onSaveAll={saveAllTo}
            onStartDrag={(paths) => void startDragFiles(paths)}
            onReveal={(p) => api.revealInFolder(p).catch(showError)}
            onRetryFailed={retryFailed}
            onBack={() => setView("workspace")}
            onCleanMore={another}
          />
        )}
        {dragHover && view !== "drop" && (!cleaning || Boolean(batchRun)) && (
          <div className="drop-overlay" aria-hidden="true">
            <div className="drop-overlay-box">{dragLabel ?? "Release to open"}</div>
          </div>
        )}
      </main>
      {sheetOpen && activeBatch && (
        <QueueSheet
          queue={queue}
          running={switcherRunning}
          onSelect={selectItem}
          onRemove={removeItem}
          onRetry={(id) => dispatch({ type: "requeue", ids: [id] })}
          onSkip={skipActive}
          onReveal={(p) => api.revealInFolder(p).catch(showError)}
          onRelink={relinkItem}
          onApplyAll={applyToAll}
          onAddFiles={() => void addFilesToQueue()}
          onAddFolder={() => void addFolderToQueue()}
          onRemoveAll={another}
          onClose={() => setSheetOpen(false)}
        />
      )}
      {settingsOpen && (
        <SettingsPopover
          settings={settings}
          models={models}
          fillerModel={fillerModel}
          hardware={hardware}
          cudaBusy={cudaBusy}
          cudaStage={cudaStage}
          cudaProgress={cudaProgress}
          cleaning={cleaning}
          previewLoading={previewLoading}
          onChange={changeSettings}
          onDownload={download}
          onDownloadFiller={() => void downloadFiller()}
          onInstallCuda={() => void installCuda()}
          onCancelCuda={cancelCuda}
          onRemoveCuda={() => void removeCuda()}
          onDiagnostics={diagnostics}
          onClose={() => setSettingsOpen(false)}
        />
      )}
      {helpOpen && <ShortcutSheet onClose={() => setHelpOpen(false)} />}
      {toast && <div className="toast">{toast}</div>}
      <div className="sr-only" aria-live="polite">
        {announcement}
      </div>
    </div>
  );
}
