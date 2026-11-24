import { useEffect, useRef } from "react";
import type { ListenMode, MediaInfo, PreviewResult } from "../types";

interface Props {
  media: MediaInfo;
  preview: PreviewResult | null;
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

      // bracket highlight
      const bx = (bStart / dur) * w;
      const bw = ((bEnd - bStart) / dur) * w;
      ctx.fillStyle = "rgba(255,255,255,0.07)";
      ctx.fillRect(bx, 0, bw, h);
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, 0.5, Math.max(0, bw - 1), h - 1);

      const useClean = pv && p.listenMode !== "original";
      const cleanArr = pv ? (p.listenMode === "noise" ? pv.waveform_noise : pv.waveform_clean) : [];

      for (let i = 0; i < n; i++) {
        const frac = i / n;
        const tm = frac * dur;
        const oi = Math.min(orig.length - 1, Math.floor(frac * orig.length));
        const ov = orig.length ? Math.abs(orig[oi]) : 0;
        const x = i * (barW + gap);
        const inBracket = tm >= bStart && tm < bEnd;

        if (useClean && inBracket && pv && cleanArr.length) {
          const ci = Math.min(
            cleanArr.length - 1,
            Math.floor(((tm - pv.start_sec) / Math.max(0.001, pv.duration_sec)) * cleanArr.length),
          );
          const cv = Math.abs(cleanArr[Math.max(0, ci)] ?? 0);
          // ghost
          ctx.fillStyle = "rgba(255,255,255,0.14)";
          const gh = Math.max(2, ov * h * 0.8);
          ctx.fillRect(x, mid - gh / 2, barW, gh);
          ctx.fillStyle = p.listenMode === "noise" ? CRIMSON : "#ffffff";
          const ch = Math.max(2, cv * h * 0.8);
          ctx.fillRect(x, mid - ch / 2, barW, ch);
        } else {
          ctx.fillStyle = inBracket ? "rgba(255,255,255,0.42)" : "rgba(255,255,255,0.2)";
          const oh = Math.max(2, ov * h * 0.8);
          ctx.fillRect(x, mid - oh / 2, barW, oh);
        }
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
