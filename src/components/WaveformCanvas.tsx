import { useEffect, useRef } from "react";
import type { ListenMode, MediaInfo, Preset, PreviewResult } from "../types";

interface Props {
  media: MediaInfo;
  preset: Preset;
  preview: PreviewResult | null;
  previewLoading: boolean;
  previewProgress: number;
  strength: number;
  listenMode: ListenMode;
  bracketStart: number;
  loopSec: number;
  position: number;
  playing: boolean;
  cleaning: boolean;
  progress: number;
  /** Click inside the bracket: move the playhead only, bracket stays put. */
  onSeek: (timeSec: number) => void;
  /** Click outside the bracket: re-center the bracket on that moment. */
  onReposition: (timeSec: number) => void;
  /** Drag / wheel / keyboard: move the bracket so it starts at `startSec`. */
  onMoveBracket: (startSec: number) => void;
  onNudge: (dir: number) => void;
}

const CRIMSON = "#e13b3b";
const CHIP_FONT = "500 10px 'JetBrains Mono', ui-monospace, Consolas, monospace";
const DRAG_THRESHOLD_PX = 3;
const INTRO_MS = 520;

const perceptualDry = (s: number) => {
  const c = Math.max(0, Math.min(1, s));
  if (c >= 0.999) return 0;
  if (c <= 0.001) return 1;
  return Math.pow(10, (-30 * c) / 20) * (1 - Math.pow(c, 4));
};

const pad2 = (n: number) => String(n).padStart(2, "0");
const fmtShort = (s: number) => {
  const t = Math.max(0, Math.floor(s));
  return `${pad2(Math.floor(t / 60))}:${pad2(t % 60)}`;
};
const fmtPrecise = (s: number) => {
  const t = Math.max(0, s);
  const m = Math.floor(t / 60);
  return `${pad2(m)}:${(t - m * 60).toFixed(1).padStart(4, "0")}`;
};

interface Ui {
  hoverX: number | null;
  drag: { id: number; startX: number; origStart: number; moved: boolean; inside: boolean } | null;
  /** Bracket start shown while dragging / wheeling, before it's committed to App state. */
  override: number | null;
  commitAt: number;
  wheelTimer: number | undefined;
}

export default function WaveformCanvas(props: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;
  const ui = useRef<Ui>({ hoverX: null, drag: null, override: null, commitAt: 0, wheelTimer: undefined });
  // last authoritative playhead sample, used to extrapolate a buttery 60fps playhead between 25Hz events
  const posSample = useRef({ pos: props.position, at: performance.now() });
  useEffect(() => {
    posSample.current = { pos: props.position, at: performance.now() };
  }, [props.position, props.playing]);

  const maxStart = () => {
    const p = propsRef.current;
    return Math.max(0, p.media.duration_sec - p.loopSec);
  };
  const clampStart = (s: number) => Math.max(0, Math.min(s, maxStart()));
  const commit = (start: number) => {
    ui.current.override = start;
    ui.current.commitAt = performance.now();
    propsRef.current.onMoveBracket(start);
  };

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let raf = 0;
    let w = 0;
    let h = 0;
    let dpr = window.devicePixelRatio || 1;
    let dispPreviewProg = 0;
    let disp: Float32Array = new Float32Array(0);
    let dispBStart = propsRef.current.bracketStart;
    let ghostA = 0;
    let mediaPath = "";
    let introT0 = 0;
    let lastT = performance.now();

    const resize = () => {
      dpr = window.devicePixelRatio || 1;
      const r = canvas.getBoundingClientRect();
      w = r.width;
      h = r.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const draw = (t: number) => {
      const p = propsRef.current;
      const u = ui.current;
      const reduced = motionQuery.matches;
      if ((window.devicePixelRatio || 1) !== dpr) resize(); // moved to another monitor
      const dt = Math.min(64, Math.max(0, t - lastT));
      lastT = t;
      // frame-rate independent easing factors
      const ease = (k: number) => (reduced ? 1 : 1 - Math.pow(1 - k, dt / 16.67));

      const dur = Math.max(0.001, p.media.duration_sec);
      ctx.clearRect(0, 0, w, h);
      const mid = h / 2;
      const px = 1 / dpr;
      const snap = (v: number) => Math.round(v * dpr) / dpr;

      // integer device-pixel bar grid → razor-crisp bars at any DPI (100%, 125%, 150%, Retina)
      const barDev = Math.max(2, Math.round(2 * dpr));
      const gapDev = Math.max(1, Math.round(2 * dpr));
      const pitch = (barDev + gapDev) / dpr;
      const barW = barDev / dpr;
      const n = Math.max(1, Math.floor((w * dpr) / (barDev + gapDev)));

      if (p.media.path !== mediaPath) {
        mediaPath = p.media.path;
        introT0 = t;
        disp = new Float32Array(n);
        dispBStart = p.bracketStart;
      } else if (disp.length !== n) {
        disp = new Float32Array(n); // resized: re-grow instantly below
        introT0 = t - INTRO_MS;
      }

      // drop pending override once App state has caught up (or after a safety timeout)
      if (u.override != null && !u.drag && u.wheelTimer === undefined) {
        if (Math.abs(p.bracketStart - u.override) < 0.001 || t - u.commitAt > 600) u.override = null;
      }

      const targetB = u.override ?? p.bracketStart;
      dispBStart = u.drag?.moved ? targetB : dispBStart + (targetB - dispBStart) * ease(0.3);
      if (Math.abs(targetB - dispBStart) < 0.002) dispBStart = targetB;

      const orig = p.media.waveform_orig;
      const pv = p.preview;
      const bStart = dispBStart;
      const bEnd = Math.min(dur, bStart + p.loopSec);

      // bracket highlight + smooth left-to-right preview progress fill
      const bx = snap((bStart / dur) * w);
      const bw = snap(((bEnd - bStart) / dur) * w);
      const showBracketLoader = !p.cleaning && p.previewLoading && u.override == null;
      const dragging = Boolean(u.drag?.moved);

      ctx.fillStyle = dragging ? "rgba(255,255,255,0.1)" : "rgba(255,255,255,0.07)";
      ctx.fillRect(bx, 0, bw, h);

      if (showBracketLoader) {
        const target = Math.max(0.03, Math.min(1, p.previewProgress));
        dispPreviewProg = dispPreviewProg + (target - dispPreviewProg) * ease(0.16);
        const fillW = Math.max(0, Math.min(bw, bw * dispPreviewProg));
        if (fillW > 0.5) {
          ctx.fillStyle = "rgba(255,255,255,0.11)";
          ctx.fillRect(bx, 0, fillW, h);
          const glowW = Math.min(24, fillW);
          const grad = ctx.createLinearGradient(bx + fillW - glowW, 0, bx + fillW, 0);
          grad.addColorStop(0, "rgba(255,255,255,0)");
          grad.addColorStop(1, "rgba(255,255,255,0.16)");
          ctx.fillStyle = grad;
          ctx.fillRect(bx + fillW - glowW, 0, glowW, h);
          ctx.fillStyle = "rgba(255,255,255,0.42)";
          ctx.fillRect(snap(bx + fillW) - px, 0, px, h);
          ctx.fillStyle = "rgba(255,255,255,0.65)";
          ctx.fillRect(bx, h - 2, fillW, 2);
        }
      } else {
        dispPreviewProg = 0;
      }

      ctx.strokeStyle = dragging ? "rgba(255,255,255,0.4)" : "rgba(255,255,255,0.22)";
      ctx.lineWidth = px;
      ctx.strokeRect(bx + px / 2, px / 2, Math.max(0, bw - px), h - px);

      const expectedDur = Math.max(1, Math.min(dur, p.bracketStart + p.loopSec) - p.bracketStart);
      const hasFreshPreview = Boolean(
        pv &&
          pv.preset === p.preset &&
          Math.abs(pv.start_sec - p.bracketStart) < 0.15 &&
          Math.abs(pv.duration_sec - expectedDur) < 0.25 &&
          !p.previewLoading &&
          u.override == null,
      );
      const useClean = hasFreshPreview && p.listenMode !== "original";
      const cleanArr = hasFreshPreview && pv ? (p.listenMode === "noise" ? pv.waveform_noise : pv.waveform_clean) : [];
      ghostA += ((useClean ? 0.14 : 0) - ghostA) * ease(0.18);

      // intro: bars grow out of the midline in a quick left→right sweep when a file lands
      const introProg = reduced ? 1 : Math.min(1, (t - introT0) / INTRO_MS);
      const kBars = ease(0.2);

      for (let i = 0; i < n; i++) {
        const frac = i / n;
        const tm = frac * dur;
        const oi = Math.min(orig.length - 1, Math.floor(frac * orig.length));
        const ov = orig.length ? Math.abs(orig[Math.max(0, oi)] ?? 0) : 0;
        const x = i * pitch;
        const inBracket = tm >= bStart && tm < bEnd;
        const cleanBar = useClean && inBracket && cleanArr.length > 0;

        let target = ov;
        if (cleanBar) {
          const ci = Math.min(cleanArr.length - 1, Math.floor(frac * cleanArr.length));
          const cv = Math.abs(cleanArr[Math.max(0, ci)] ?? 0);
          if (p.listenMode === "cleaned") {
            const dry = perceptualDry(p.strength / 100);
            target = cv + dry * (ov - cv);
          } else {
            target = cv;
          }
        }
        if (frac > introProg * 1.15 - 0.15) target = 0;
        disp[i] += (target - disp[i]) * kBars;

        // ghost of the original, fading in under the cleaned bars
        if (inBracket && ghostA > 0.004) {
          ctx.fillStyle = `rgba(255,255,255,${ghostA.toFixed(3)})`;
          const gh = snap(Math.max(2, ov * h * 0.8 * Math.min(1, introProg * 1.5)));
          ctx.fillRect(x, snap(mid - gh / 2), barW, gh);
        }

        ctx.fillStyle = cleanBar
          ? p.listenMode === "noise"
            ? CRIMSON
            : "#ffffff"
          : inBracket
            ? showBracketLoader
              ? "rgba(255,255,255,0.22)"
              : "rgba(255,255,255,0.42)"
            : "rgba(255,255,255,0.2)";
        const bh = snap(Math.max(2, disp[i] * h * 0.8));
        ctx.fillRect(x, snap(mid - bh / 2), barW, bh);
      }

      // minimalist circular loading indicator centered inside selected bracket whenever preview is computing
      if (showBracketLoader && w > 0 && h > 0) {
        const cx = Math.max(18, Math.min(w - 18, bx + bw / 2));
        const cy = mid;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, 14, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
        ctx.fill();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
        ctx.lineWidth = 1;
        ctx.stroke();

        const r = 7.5;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
        ctx.lineWidth = 1.75;
        ctx.stroke();

        const startAngle = reduced ? -Math.PI / 2 : (t / 135) % (Math.PI * 2);
        ctx.beginPath();
        ctx.arc(cx, cy, r, startAngle, startAngle + Math.PI * 1.35);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.75;
        ctx.lineCap = "round";
        ctx.stroke();
        ctx.restore();
      }

      // cleaning scanline + progress
      if (p.cleaning) {
        const sweep = reduced ? 0.5 : (t / 1800) % 1;
        const sx = snap(sweep * w);
        const g = ctx.createLinearGradient(sx - 60, 0, sx, 0);
        g.addColorStop(0, "rgba(255,255,255,0)");
        g.addColorStop(1, "rgba(255,255,255,0.22)");
        ctx.fillStyle = g;
        ctx.fillRect(sx - 60, 0, 60, h);
        ctx.fillStyle = "#fff";
        ctx.fillRect(sx, 0, Math.max(px, snap(1.5)), h);
        ctx.fillRect(0, h - 2, (Math.max(0, Math.min(100, p.progress)) / 100) * w, 2);
      }

      // hover cursor hairline
      const hx = u.hoverX;
      if (hx != null && !p.cleaning && !dragging) {
        ctx.fillStyle = "rgba(255,255,255,0.3)";
        ctx.fillRect(snap(hx), 0, px, h);
      }

      // playhead (extrapolated between backend ticks while playing, clamped to the loop)
      let pos = p.position;
      if (p.playing && !dragging) {
        const ahead = Math.min(0.12, (performance.now() - posSample.current.at) / 1000);
        const est = posSample.current.pos + ahead;
        pos = est < bEnd ? est : posSample.current.pos;
      }
      const phx = snap(Math.max(0, Math.min(w - 1, (pos / dur) * w)));
      ctx.fillStyle = CRIMSON;
      ctx.fillRect(phx, 0, Math.max(1, Math.round(1.5 * dpr)) / dpr, h);

      // timecode chip: hover time, or the bracket range while dragging
      if (!p.cleaning && (dragging || hx != null)) {
        const label = dragging ? `${fmtShort(bStart)} – ${fmtShort(bEnd)}` : fmtPrecise((hx! / Math.max(1, w)) * dur);
        ctx.font = CHIP_FONT;
        const tw = ctx.measureText(label).width;
        const cw = Math.ceil(tw + 12);
        const ch = 18;
        const anchor = dragging ? bx + bw / 2 : hx!;
        const cx = snap(Math.max(6, Math.min(w - cw - 6, anchor - cw / 2)));
        const cy = 6;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") ctx.roundRect(cx + px / 2, cy + px / 2, cw, ch, 9);
        else ctx.rect(cx + px / 2, cy + px / 2, cw, ch);
        ctx.fillStyle = "rgba(0,0,0,0.82)";
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.18)";
        ctx.lineWidth = px;
        ctx.stroke();
        ctx.fillStyle = "#f4f4f5";
        ctx.textBaseline = "middle";
        ctx.fillText(label, cx + 6, cy + ch / 2 + 0.5);
      }

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);

    // scroll-wheel / trackpad nudging of the bracket; committed once the gesture settles
    const onWheel = (e: WheelEvent) => {
      const p = propsRef.current;
      const u = ui.current;
      if (p.cleaning || u.drag) return;
      const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      if (!delta) return;
      e.preventDefault();
      const step = Math.max(0.5, p.loopSec / 10) * Math.sign(delta);
      u.override = clampStart((u.override ?? p.bracketStart) + step);
      window.clearTimeout(u.wheelTimer);
      u.wheelTimer = window.setTimeout(() => {
        u.wheelTimer = undefined;
        if (u.override != null) commit(u.override);
      }, 220);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("wheel", onWheel);
      window.clearTimeout(ui.current.wheelTimer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const geometry = (clientX: number) => {
    const c = canvasRef.current!;
    const r = c.getBoundingClientRect();
    const p = propsRef.current;
    const dur = Math.max(0.001, p.media.duration_sec);
    const x = Math.max(0, Math.min(r.width, clientX - r.left));
    const b = ui.current.override ?? p.bracketStart;
    const x0 = (b / dur) * r.width;
    const x1 = (Math.min(dur, b + p.loopSec) / dur) * r.width;
    return { x, w: r.width, dur, inside: x >= x0 && x <= x1, b, bEnd: Math.min(dur, b + p.loopSec) };
  };

  const setCursor = (inside: boolean) => {
    const c = canvasRef.current;
    if (!c) return;
    const p = propsRef.current;
    const draggable = p.loopSec < p.media.duration_sec;
    c.style.cursor = p.cleaning ? "default" : ui.current.drag?.moved ? "grabbing" : inside && draggable ? "grab" : "pointer";
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || props.cleaning) return;
    const g = geometry(e.clientX);
    e.currentTarget.setPointerCapture(e.pointerId);
    ui.current.drag = { id: e.pointerId, startX: g.x, origStart: g.b, moved: false, inside: g.inside };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const g = geometry(e.clientX);
    const u = ui.current;
    u.hoverX = g.x;
    const d = u.drag;
    if (d && d.id === e.pointerId && d.inside && props.loopSec < props.media.duration_sec) {
      const dx = g.x - d.startX;
      if (!d.moved && Math.abs(dx) > DRAG_THRESHOLD_PX) d.moved = true;
      if (d.moved) u.override = clampStart(d.origStart + (dx / Math.max(1, g.w)) * g.dur);
    }
    setCursor(g.inside);
  };

  const endDrag = (e: React.PointerEvent<HTMLCanvasElement>, cancelled: boolean) => {
    const u = ui.current;
    const d = u.drag;
    if (!d || d.id !== e.pointerId) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    u.drag = null;
    if (cancelled) {
      u.override = null;
      return;
    }
    const g = geometry(e.clientX);
    if (d.moved && u.override != null) {
      commit(u.override);
    } else if (d.inside) {
      props.onSeek(Math.max(g.b, Math.min(g.bEnd - 0.05, (g.x / Math.max(1, g.w)) * g.dur)));
    } else {
      props.onReposition((g.x / Math.max(1, g.w)) * g.dur);
    }
    setCursor(geometry(e.clientX).inside);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (e.shiftKey || e.metaKey || e.ctrlKey || e.altKey || props.cleaning) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      props.onNudge(e.key === "ArrowLeft" ? -1 : 1);
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      commit(e.key === "Home" ? 0 : maxStart());
    }
  };

  const bEnd = Math.min(props.media.duration_sec, props.bracketStart + props.loopSec);
  return (
    <canvas
      ref={canvasRef}
      className="waveform"
      tabIndex={0}
      role="slider"
      aria-label="Preview bracket — drag, scroll, or use arrow keys to move"
      aria-valuemin={0}
      aria-valuemax={Math.round(props.media.duration_sec)}
      aria-valuenow={Math.round(props.bracketStart)}
      aria-valuetext={`${fmtShort(props.bracketStart)} to ${fmtShort(bEnd)}`}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={(e) => endDrag(e, false)}
      onPointerCancel={(e) => endDrag(e, true)}
      onPointerLeave={() => {
        if (!ui.current.drag) ui.current.hoverX = null;
      }}
      onKeyDown={onKeyDown}
    />
  );
}
