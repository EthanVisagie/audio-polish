import { useEffect, useRef } from "react";
import type { ListenMode, MediaInfo, Preset, PreviewResult } from "../types";

interface Props {
  media: MediaInfo;
  preset: Preset;
  preview: PreviewResult | null;
  previewLoading: boolean;
  previewProgress: number;
  listenMode: ListenMode;
  bracketStart: number;
  loopSec: number;
  position: number;
  cleaning: boolean;
  progress: number;
  onPick: (timeSec: number) => void;
}

const CRIMSON = "#e13b3b";

export default function WaveformCanvas(props: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0;
    let w = 0;
    let h = 0;
    let dispPreviewProg = 0;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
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
      const dur = Math.max(0.001, p.media.duration_sec);
      ctx.clearRect(0, 0, w, h);
      const mid = h / 2;
      const barW = 2;
      const gap = 2;
      const n = Math.max(1, Math.floor(w / (barW + gap)));
      const orig = p.media.waveform_orig;
      const pv = p.preview;
      const bStart = p.bracketStart;
      const bEnd = Math.min(dur, bStart + p.loopSec);

      // bracket highlight + smooth left-to-right preview progress fill
      const bx = (bStart / dur) * w;
      const bw = ((bEnd - bStart) / dur) * w;
      const showBracketLoader = !p.cleaning && p.previewLoading;

      ctx.fillStyle = "rgba(255,255,255,0.07)";
      ctx.fillRect(bx, 0, bw, h);

      if (showBracketLoader) {
        const target = Math.max(0.03, Math.min(1, p.previewProgress));
        dispPreviewProg = reduced ? target : dispPreviewProg + (target - dispPreviewProg) * 0.16;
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
          ctx.fillRect(bx + fillW - 1, 0, 1, h);
          ctx.fillStyle = "rgba(255,255,255,0.65)";
          ctx.fillRect(bx, h - 2, fillW, 2);
        }
      } else {
        dispPreviewProg = 0;
      }

      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, 0.5, Math.max(0, bw - 1), h - 1);

      const expectedDur = Math.max(1, bEnd - bStart);
      const hasFreshPreview = Boolean(
        pv &&
          pv.preset === p.preset &&
          Math.abs(pv.start_sec - bStart) < 0.15 &&
          Math.abs(pv.duration_sec - expectedDur) < 0.25 &&
          !p.previewLoading,
      );
      const useClean = hasFreshPreview && p.listenMode !== "original";
      const cleanArr = hasFreshPreview && pv ? (p.listenMode === "noise" ? pv.waveform_noise : pv.waveform_clean) : [];

      for (let i = 0; i < n; i++) {
        const frac = i / n;
        const tm = frac * dur;
        const oi = Math.min(orig.length - 1, Math.floor(frac * orig.length));
        const ov = orig.length ? Math.abs(orig[oi]) : 0;
        const x = i * (barW + gap);
        const inBracket = tm >= bStart && tm < bEnd;

        if (useClean && inBracket && cleanArr.length) {
          const ci = Math.min(cleanArr.length - 1, Math.floor(frac * cleanArr.length));
          const cv = Math.abs(cleanArr[Math.max(0, ci)] ?? 0);
          // ghost
          ctx.fillStyle = "rgba(255,255,255,0.14)";
          const gh = Math.max(2, ov * h * 0.8);
          ctx.fillRect(x, mid - gh / 2, barW, gh);
          ctx.fillStyle = p.listenMode === "noise" ? CRIMSON : "#ffffff";
          const ch = Math.max(2, cv * h * 0.8);
          ctx.fillRect(x, mid - ch / 2, barW, ch);
        } else {
          ctx.fillStyle = inBracket
            ? showBracketLoader
              ? "rgba(255,255,255,0.22)"
              : "rgba(255,255,255,0.42)"
            : "rgba(255,255,255,0.2)";
          const oh = Math.max(2, ov * h * 0.8);
          ctx.fillRect(x, mid - oh / 2, barW, oh);
        }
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
        const sx = sweep * w;
        const g = ctx.createLinearGradient(sx - 60, 0, sx, 0);
        g.addColorStop(0, "rgba(255,255,255,0)");
        g.addColorStop(1, "rgba(255,255,255,0.22)");
        ctx.fillStyle = g;
        ctx.fillRect(sx - 60, 0, 60, h);
        ctx.fillStyle = "#fff";
        ctx.fillRect(sx, 0, 1.5, h);
        ctx.fillRect(0, h - 2, (Math.max(0, Math.min(100, p.progress)) / 100) * w, 2);
      }

      // playhead
      const px = Math.max(0, Math.min(w - 1, (p.position / dur) * w));
      ctx.fillStyle = CRIMSON;
      ctx.fillRect(px, 0, 1.5, h);

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, []);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    props.onPick(frac * props.media.duration_sec);
  };

  return <canvas ref={canvasRef} className="waveform" onClick={handleClick} />;
}
