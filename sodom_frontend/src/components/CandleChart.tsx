import { useEffect, useRef } from "react";
import {
  CandlestickSeries,
  HistogramSeries,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type UTCTimestamp,
} from "lightweight-charts";
import { useStore } from "../store";

/** Candlestick + volume chart. Owns zoom/pan and publishes the crosshair time. */
export function CandleChart({ onReady }: { onReady?: (chart: IChartApi | null) => void }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const { candles, setSelectedTs, setHoveredBar, loading } = useStore();

  // Create the chart once.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      layout: {
        background: { color: "#101317" },
        textColor: "#a7b2bf",
        fontSize: 11,
        fontFamily: "JetBrains Mono, Cascadia Mono, Consolas, monospace",
        panes: { separatorColor: "#232b34", separatorHoverColor: "#2f3944" },
      },
      grid: {
        vertLines: { color: "#1a2027" },
        horzLines: { color: "#1a2027" },
      },
      rightPriceScale: {
        borderColor: "#232b34",
        scaleMargins: { top: 0.08, bottom: 0.26 },
      },
      timeScale: {
        borderColor: "#232b34",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 4,
        barSpacing: 6,
        minBarSpacing: 0.4,
      },
      crosshair: {
        mode: 0,
        vertLine: { color: "#4c9eff", width: 1, style: 2, labelBackgroundColor: "#1d3a5c" },
        horzLine: { color: "#4c9eff", width: 1, style: 2, labelBackgroundColor: "#1d3a5c" },
      },
      handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      autoSize: true,
      localization: {
        priceFormatter: (price: number) =>
          price.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 2 }),
      },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderUpColor: "#26a69a",
      borderDownColor: "#ef5350",
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
      priceLineColor: "#4c9eff",
      priceLineStyle: 2,
    });
    candleSeries.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: 0.28 } });

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "vol",
      lastValueVisible: false,
      priceLineVisible: false,
    });
    chart.priceScale("vol").applyOptions({
      scaleMargins: { top: 0.78, bottom: 0 },
      visible: false,
    });

    chart.subscribeCrosshairMove((param: MouseEventParams) => {
      if (!param.time) {
        setHoveredBar(null);
        return;
      }
      const ms = (param.time as number) * 1000;
      setSelectedTs(ms);
      const data = param.seriesData.get(candleSeries) as
        | { open: number; high: number; low: number; close: number }
        | undefined;
      if (data) {
        setHoveredBar({
          t: ms,
          o: data.open,
          h: data.high,
          l: data.low,
          c: data.close,
          v: 0,
          buyV: 0,
          sellV: 0,
          n: 0,
        });
      }
    });

    chartRef.current = chart;
    candleRef.current = candleSeries;
    volumeRef.current = volumeSeries;
    onReady?.(chart);

    return () => {
      onReady?.(null);
      chart.remove();
      chartRef.current = null;
      candleRef.current = null;
      volumeRef.current = null;
    };
  }, [onReady, setHoveredBar, setSelectedTs]);

  // Push new data.
  useEffect(() => {
    const candleSeries = candleRef.current;
    const volumeSeries = volumeRef.current;
    if (!candleSeries || !volumeSeries || !candles) return;

    const bars = candles.bars;
    candleSeries.setData(
      bars.map((b) => ({
        time: (b.t / 1000) as UTCTimestamp,
        open: b.o,
        high: b.h,
        low: b.l,
        close: b.c,
      })),
    );
    volumeSeries.setData(
      bars.map((b) => ({
        time: (b.t / 1000) as UTCTimestamp,
        value: b.v,
        color: b.c >= b.o ? "rgba(38,166,154,0.42)" : "rgba(239,83,80,0.42)",
      })),
    );
    const chart = chartRef.current;
    if (!chart || bars.length === 0) return;

    // Show the tail of the loaded window. Scrolling inside it never reloads;
    // moving to another window is an explicit action (toolbar / arrow keys).
    const keep = Math.min(bars.length, 160);
    chart.timeScale().setVisibleLogicalRange({
      from: Math.max(0, bars.length - keep),
      to: bars.length - 1,
    });
  }, [candles]);

  return (
    <div className="chart-sweep" ref={containerRef} data-loading={loading || undefined}>
      {!candles && !loading ? (
        <div className="overlay-empty">
          <strong>No bars loaded</strong>
          <span className="hint">Select a source in the toolbar to load market data.</span>
        </div>
      ) : null}
    </div>
  );
}
