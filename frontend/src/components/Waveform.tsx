"use client";

import { useEffect, useRef } from "react";

/** Live waveform: the customer's mic (teal) and the agent's voice (stone), drawn from AnalyserNodes. */
export function Waveform({ mic, out, active }: { mic: AnalyserNode | null; out: AnalyserNode | null; active: boolean }) {
  const canvas = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const ctx = el.getContext("2d");
    if (!ctx) return;
    let raf = 0;
    const micBuf = new Uint8Array(512);
    const outBuf = new Uint8Array(512);
    const bars = 40;

    const level = (an: AnalyserNode | null, buf: Uint8Array, i: number) => {
      if (!an) return 0;
      const span = Math.floor(buf.length / bars);
      let peak = 0;
      for (let j = i * span; j < (i + 1) * span; j++) peak = Math.max(peak, Math.abs(buf[j] - 128) / 128);
      return peak;
    };

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = el.clientWidth * dpr;
      const h = el.clientHeight * dpr;
      if (el.width !== w) el.width = w;
      if (el.height !== h) el.height = h;
      ctx.clearRect(0, 0, w, h);
      mic?.getByteTimeDomainData(micBuf);
      out?.getByteTimeDomainData(outBuf);
      const gap = 3 * dpr;
      const bw = (w - gap * (bars - 1)) / bars;
      if (bw <= 0 || h <= 0) {
        // The panel is collapsing (e.g. the call just ended): nothing to draw, and roundRect throws on negatives.
        raf = requestAnimationFrame(draw);
        return;
      }
      for (let i = 0; i < bars; i++) {
        const m = level(mic, micBuf, i);
        const o = level(out, outBuf, i);
        const v = Math.max(m, o);
        const bh = Math.max(2 * dpr, Math.min(h, v * h * 1.8));
        ctx.fillStyle = o > m ? "#78716c" : "#0f766e";
        ctx.globalAlpha = active ? 0.9 : 0.25;
        const x = i * (bw + gap);
        ctx.beginPath();
        ctx.roundRect(x, (h - bh) / 2, bw, bh, Math.max(0, Math.min(bw, bh) / 2));
        ctx.fill();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [mic, out, active]);

  return <canvas ref={canvas} className="h-10 w-full" aria-hidden />;
}
