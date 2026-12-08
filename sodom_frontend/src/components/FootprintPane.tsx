import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { IChartApi } from "lightweight-charts";
import { fmt } from "../api";
import { tickLabel, useStore } from "../store";

export interface FootprintHover {
  t: number;
  price: number;
  buy: number;
  sell: number;
  n: number;
  imbalance: number;
}

interface Props {
  chart: IChartApi | null;
  rangeVersion: number;
  onHover: (cell: FootprintHover | null) => void;
}

/**
 * Aggressor-classified volume at price, x-synchronised with the candle chart.
 *
 * Cell colour is the buy/sell imbalance of that price level inside the bar;
 * text is the actual volume on each side. Nothing is interpolated.
 */
export function FootprintPane({ chart, rangeVersion, onHover }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const { footprint, footprintReason, layout } = useStore();
  const [size, setSize] = useState({ width: 0, height: 0 });
  const hoverRef = useRef<FootprintHover | null>(null);

  useEffect(() => {
    const element = wrapRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width: Math.max(0, Math.floor(width)), height: Math.max(0, Math.floor(height)) });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const visible = useMemo(() => {
    if (!chart || !footprint) return [];
    const timeScale = chart.timeScale();
    const logical = timeScale.getVisibleLogicalRange();
    if (!logical) return [];
    const items = footprint.bars.map((bar) => {
      const coordinate = timeScale.timeToCoordinate((bar.t / 1000) as never);
      return { bar, x: coordinate === null ? null : (coordinate as unknown as number) };
    });
    return items.filter(
      (item): item is { bar: (typeof footprint.bars)[number]; x: number } =>
        item.x !== null && item.x >= -60 && item.x <= size.width + 60,
    );
  }, [chart, footprint, rangeVersion, size.width]);

  const geometry = useMemo(() => {
    if (visible.length === 0) return null;
    let min = Infinity;
    let max = -Infinity;
    let maxVolume = 0;
    for (const { bar } of visible) {
      for (const level of bar.levels) {
        if (level.p < min) min = level.p;
        if (level.p > max) max = level.p;
        const total = level.buy + level.sell;
        if (total > maxVolume) maxVolume = total;
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) return null;
    const step = visible[0].bar.levels.length > 1 ? Math.abs(visible[0].bar.levels[1].p - visible[0].bar.levels[0].p) : 1;
    // Pad by one row so the extremes are not clipped.
    return { min: min - step, max: max + step, step, maxVolume };
  }, [visible]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = size.width;
    const height = size.height;
    if (width === 0 || height === 0) return;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#101317";
    ctx.fillRect(0, 0, width, height);

    if (!geometry || visible.length === 0) {
      ctx.fillStyle = "#6f7c8a";
      ctx.font = "11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      const message = footprint
        ? "No footprint cells in view"
        : footprintReason
          ? `Footprint unavailable: ${footprintReason}`
          : "Footprint unavailable: waiting for the window to load";
      // Wrap long backend messages instead of clipping them at the pane edge.
      const words = message.split(" ");
      const lines: string[] = [];
      let line = "";
      for (const word of words) {
        const candidate = line ? `${line} ${word}` : word;
        if (ctx.measureText(candidate).width > width - 24 && line) {
          lines.push(line);
          line = word;
        } else {
          line = candidate;
        }
      }
      if (line) lines.push(line);
      lines.slice(0, 4).forEach((text, index) => {
        ctx.fillText(text, width / 2, height / 2 + (index - (Math.min(lines.length, 4) - 1) / 2) * 15);
      });
      return;
    }

    const priceToY = (price: number) =>
      height - ((price - geometry.min) / (geometry.max - geometry.min)) * height;

    // Price grid every N rows so labels stay readable.
    const rowHeight = height / ((geometry.max - geometry.min) / geometry.step);
    const labelEvery = Math.max(1, Math.ceil(18 / Math.max(rowHeight, 1)));
    ctx.strokeStyle = "#171d24";
    ctx.fillStyle = "#5c6773";
    ctx.font = "9px JetBrains Mono, Consolas, monospace";
    ctx.textAlign = "left";
    let row = 0;
    for (let price = geometry.min; price <= geometry.max; price += geometry.step) {
      const y = Math.round(priceToY(price)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
      if (row % labelEvery === 0) ctx.fillText(fmt.price(price, 0), 2, y - 2);
      row += 1;
    }

    // Column widths from neighbouring x positions.
    const xs = visible.map((item) => item.x);
    const spacing =
      xs.length > 1
        ? Math.max(2, Math.min(...xs.slice(1).map((x, i) => Math.abs(x - xs[i])).filter((d) => d > 0.5)))
        : 12;

    for (let i = 0; i < visible.length; i += 1) {
      const { bar, x } = visible[i];
      const left = x - spacing / 2;
      ctx.strokeStyle = "#1c232b";
      ctx.beginPath();
      ctx.moveTo(Math.round(left) + 0.5, 0);
      ctx.lineTo(Math.round(left) + 0.5, height);
      ctx.stroke();

      for (const level of bar.levels) {
        const yTop = priceToY(level.p + geometry.step / 2);
        const yBottom = priceToY(level.p - geometry.step / 2);
        const cellHeight = Math.max(1, yBottom - yTop - 1);
        if (cellHeight < 1.5) continue;

        const intensity = Math.min(1, level.rel);
        const imbalance = level.imbalance;
        // Green when buyers aggressed, red when sellers did; brightness = size.
        const base = imbalance >= 0 ? [38, 166, 154] : [239, 83, 80];
        ctx.fillStyle = `rgba(${base[0]},${base[1]},${base[2]},${0.08 + intensity * 0.42})`;
        ctx.fillRect(left + 0.5, yTop + 0.5, spacing - 1, cellHeight);

        if (Math.abs(imbalance) >= 0.6 && level.buy + level.sell > 0) {
          ctx.strokeStyle = imbalance > 0 ? "rgba(119,211,138,0.75)" : "rgba(240,138,138,0.75)";
          ctx.lineWidth = 1;
          ctx.strokeRect(left + 1, yTop + 1, spacing - 2, cellHeight - 1);
        }

        if (spacing > 30 && cellHeight > 9) {
          ctx.font = "9px JetBrains Mono, Consolas, monospace";
          ctx.textAlign = "center";
          const cx = left + spacing / 2;
          const cy = yTop + cellHeight / 2 + 3;
          ctx.fillStyle = "rgba(230,240,235,0.92)";
          ctx.fillText(fmt.compact(level.buy), cx - spacing * 0.19, cy);
          ctx.fillStyle = "rgba(240,190,190,0.92)";
          ctx.fillText(fmt.compact(level.sell), cx + spacing * 0.19, cy);
        }
      }

      // Time label under every ~6th visible bar.
      if (i % 6 === 0) {
        ctx.fillStyle = "#5c6773";
        ctx.font = "9px JetBrains Mono, Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(fmt.time(bar.t), left + spacing / 2, height - 3);
      }
    }
  }, [geometry, size.height, size.width, visible, footprint, footprintReason]);

  useEffect(() => {
    draw();
  }, [draw]);

  const handleMove = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (!geometry || visible.length === 0) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const nearest = visible.reduce(
      (best, item) => (Math.abs(item.x - x) < Math.abs(best.x - x) ? item : best),
      visible[0],
    );
    if (Math.abs(nearest.x - x) > 40) {
      onHover(null);
      hoverRef.current = null;
      return;
    }
    const price = geometry.max - (y / rect.height) * (geometry.max - geometry.min);
    let best: FootprintHover | null = null;
    for (const level of nearest.bar.levels) {
      if (Math.abs(level.p - price) <= geometry.step * 0.5) {
        best = {
          t: nearest.bar.t,
          price: level.p,
          buy: level.buy,
          sell: level.sell,
          n: level.n,
          imbalance: level.imbalance,
        };
        break;
      }
    }
    hoverRef.current = best;
    onHover(best);
  };

  return (
    <div ref={wrapRef} style={{ position: "absolute", inset: 0 }}>
      <canvas
        ref={canvasRef}
        className="chart-canvas"
        onMouseMove={handleMove}
        onMouseLeave={() => onHover(null)}
      />
      <div
        style={{
          position: "absolute",
          top: 4,
          right: 6,
          display: "flex",
          gap: 10,
          fontFamily: "var(--mono)",
          fontSize: 9.5,
          color: "var(--text-2)",
          pointerEvents: "none",
          background: "rgba(16,19,23,0.72)",
          padding: "2px 5px",
        }}
      >
        <span>b/s volume by price</span>
        <span>{footprint ? `tick ${tickLabel(footprint.tick)}` : ""}</span>
        <span>{layout.footprint > 0 ? "" : ""}</span>
      </div>
    </div>
  );
}
