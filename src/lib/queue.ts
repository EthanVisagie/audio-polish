import type { CleanResult, Preset, ScannedFile } from "../types";

export type ItemStatus = "queued" | "loading" | "processing" | "done" | "failed" | "skipped" | "cancelled";

export interface QueueItem {
  id: string;
  path: string;
  fileName: string;
  ext: string;
  sizeBytes: number;
  durationSec?: number;
  isVideo?: boolean;
  unreadable?: string;
  custom: boolean;
  preset: Preset;
  strength: number;
  status: ItemStatus;
  error?: string;
  result?: CleanResult;
}

export interface QueueState {
  items: QueueItem[];
  selectedId: string | null;
  base: { preset: Preset; strength: number };
}

export type QueueAction =
  | { type: "replace"; files: ScannedFile[]; base: QueueState["base"] }
  | { type: "append"; files: ScannedFile[] }
  | { type: "probe"; path: string; durationSec?: number; isVideo: boolean; error?: string }
  | { type: "select"; id: string }
  | { type: "remove"; id: string }
  | { type: "removeAll" }
  | { type: "edit"; id: string; preset?: Preset; strength?: number }
  | { type: "unlink"; id: string }
  | { type: "relink"; id: string }
  | { type: "applyToAll"; id: string }
  | {
      type: "status";
      id: string;
      status: ItemStatus;
      error?: string;
      unreadable?: string;
      result?: CleanResult;
    }
  | { type: "requeue"; ids: string[] };

const isWindows =
  typeof navigator !== "undefined" && /Win/i.test(navigator.platform || navigator.userAgent);
const isMac =
  typeof navigator !== "undefined" && /Mac/i.test(navigator.platform || navigator.userAgent);

/** Normalize path for comparison/dedupe (case-insensitive on Windows/macOS; backslash-normalized on Windows). */
export function normPath(p: string): string {
  if (isWindows) return p.replace(/\//g, "\\").toLowerCase();
  if (isMac) return p.toLowerCase();
  return p;
}

export function pathsEqual(a: string, b: string): boolean {
  return normPath(a) === normPath(b);
}

export function emptyQueue(base: QueueState["base"]): QueueState {
  return { items: [], selectedId: null, base };
}

export function differsFromBase(item: QueueItem, base: QueueState["base"]): boolean {
  return item.preset !== base.preset || item.strength !== base.strength;
}

export function pendingItems(items: QueueItem[]): QueueItem[] {
  return items.filter(
    (i) =>
      !i.unreadable &&
      (i.status === "queued" || i.status === "failed" || i.status === "skipped" || i.status === "cancelled"),
  );
}

export function customCount(state: QueueState): number {
  return state.items.filter((i) => i.custom && differsFromBase(i, state.base)).length;
}

export function shortPresetLabel(p: Preset): string {
  if (p === "isolate") return "Isolate";
  if (p === "enhance") return "Enhance";
  return "Rescue";
}

/** Middle-ellipsis that preserves the file extension and tail of the stem. */
export function midEllipsis(name: string, max = 40): string {
  if (name.length <= max) return name;
  if (max <= 4) return name.slice(0, max);
  const dot = name.lastIndexOf(".");
  const extLen = dot > 0 && name.length - dot <= 8 ? name.length - dot : 0;
  const tailLen = Math.min(Math.max(extLen + 6, Math.floor((max - 1) * 0.38)), max - 4);
  const headLen = max - 1 - tailLen;
  return name.slice(0, headLen) + "…" + name.slice(name.length - tailLen);
}

function makeItem(f: ScannedFile, base: QueueState["base"]): QueueItem {
  const id =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  return {
    id,
    path: f.path,
    fileName: f.file_name,
    ext: f.extension,
    sizeBytes: f.size_bytes,
    custom: false,
    preset: base.preset,
    strength: base.strength,
    status: "queued",
  };
}

function withEditedValues(item: QueueItem, preset: Preset, strength: number, custom: boolean): QueueItem {
  const changed = item.preset !== preset || item.strength !== strength;
  const status: ItemStatus = changed && item.status === "done" ? "queued" : item.status;
  return { ...item, custom, preset, strength, status };
}

export function queueReducer(state: QueueState, action: QueueAction): QueueState {
  switch (action.type) {
    case "replace": {
      const items = action.files.map((f) => makeItem(f, action.base));
      return {
        items,
        selectedId: items[0]?.id ?? null,
        base: { ...action.base },
      };
    }

    case "append": {
      if (action.files.length === 0) return state;
      const seen = new Set(state.items.map((i) => normPath(i.path)));
      const added: QueueItem[] = [];
      for (const f of action.files) {
        const key = normPath(f.path);
        if (seen.has(key)) continue;
        seen.add(key);
        added.push(makeItem(f, state.base));
      }
      if (added.length === 0) return state;
      const items = [...state.items, ...added];
      return {
        ...state,
        items,
        selectedId: state.selectedId ?? added[0].id,
      };
    }

    case "probe": {
      const targetKey = normPath(action.path);
      let changed = false;
      const items = state.items.map((item) => {
        if (normPath(item.path) !== targetKey) return item;
        changed = true;
        return {
          ...item,
          durationSec: action.durationSec ?? item.durationSec,
          isVideo: action.isVideo,
          unreadable: action.error ?? undefined,
        };
      });
      return changed ? { ...state, items } : state;
    }

    case "select": {
      if (state.selectedId === action.id) return state;
      if (!state.items.some((i) => i.id === action.id)) return state;
      return { ...state, selectedId: action.id };
    }

    case "remove": {
      const idx = state.items.findIndex((i) => i.id === action.id);
      if (idx === -1) return state;
      const items = state.items.filter((i) => i.id !== action.id);
      let selectedId = state.selectedId;
      if (selectedId === action.id) {
        selectedId = items[idx]?.id ?? items[idx - 1]?.id ?? null;
      }
      return { ...state, items, selectedId };
    }

    case "removeAll":
      return { ...state, items: [], selectedId: null };

    case "edit": {
      const target = state.items.find((i) => i.id === action.id);
      if (!target) return state;
      const nextPreset = action.preset ?? target.preset;
      const nextStrength = action.strength ?? target.strength;
      if (!target.custom) {
        const nextBase = { preset: nextPreset, strength: nextStrength };
        const items = state.items.map((item) =>
          item.custom ? item : withEditedValues(item, nextPreset, nextStrength, false),
        );
        return { ...state, base: nextBase, items };
      }
      const items = state.items.map((item) =>
        item.id === action.id ? withEditedValues(item, nextPreset, nextStrength, true) : item,
      );
      return { ...state, items };
    }

    case "unlink": {
      const items = state.items.map((item) => (item.id === action.id ? { ...item, custom: true } : item));
      return { ...state, items };
    }

    case "relink": {
      const items = state.items.map((item) =>
        item.id === action.id ? withEditedValues(item, state.base.preset, state.base.strength, false) : item,
      );
      return { ...state, items };
    }

    case "applyToAll": {
      const target = state.items.find((i) => i.id === action.id);
      if (!target) return state;
      const nextBase = { preset: target.preset, strength: target.strength };
      const items = state.items.map((item) => withEditedValues(item, nextBase.preset, nextBase.strength, false));
      return { ...state, base: nextBase, items };
    }

    case "status": {
      const clearErr =
        action.status === "queued" ||
        action.status === "loading" ||
        action.status === "processing" ||
        action.status === "done";
      const items = state.items.map((item) => {
        if (item.id !== action.id) return item;
        return {
          ...item,
          status: action.status,
          error: action.error !== undefined ? action.error : clearErr ? undefined : item.error,
          unreadable: action.unreadable !== undefined ? action.unreadable : item.unreadable,
          result: action.result !== undefined ? action.result : item.result,
        };
      });
      return { ...state, items };
    }

    case "requeue": {
      const idSet = new Set(action.ids);
      const items = state.items.map((item) =>
        idSet.has(item.id) ? { ...item, status: "queued" as const, error: undefined } : item,
      );
      return { ...state, items };
    }
  }
}

/** Drag-over overlay copy matching D2 & §5.1 rules. */
export function dragOverlayLabel(
  paths: string[] | undefined,
  queueLen: number,
  running: boolean,
  supportedExts: readonly string[],
): string {
  const addMode = queueLen >= 2 || running;
  if (!paths || paths.length === 0) {
    return addMode ? "Release to add" : "Release to open";
  }
  if (paths.length === 1) {
    const p = paths[0];
    const base = p.split(/[\\/]/).pop() ?? p;
    const dot = base.lastIndexOf(".");
    const ext = dot > 0 ? base.slice(dot + 1).toLowerCase() : "";
    const isMedia = ext.length > 0 && supportedExts.includes(ext);
    const looksLikeFolder = ext.length === 0;
    if (addMode) {
      return looksLikeFolder ? "Release to add folder" : "Release to add file";
    }
    if (queueLen === 1) {
      if (isMedia) return "Release to open";
      if (looksLikeFolder) return "Release to add folder";
      return "Release to open";
    }
    return looksLikeFolder ? "Release to open folder" : "Release to open";
  }
  const verb = queueLen === 0 && !running ? "open" : "add";
  return `Release to ${verb} ${paths.length} files`;
}
