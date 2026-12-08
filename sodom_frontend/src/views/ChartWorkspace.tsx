import { useCallback, useEffect, useRef, useState } from "react";
import type { IChartApi } from "lightweight-charts";
import { CandleChart } from "../components/CandleChart";
import { ChartToolbar } from "../components/ChartToolbar";
import { DataInspector } from "../components/DataInspector";
import { FootprintPane, type FootprintHover } from "../components/FootprintPane";
import { LobPane } from "../components/LobPane";
import { TIMEFRAMES, useStore } from "../store";

export function ChartWorkspace() {
  const { layout, setLayout, loading, error, notice, candles, reload, setInterval } = useStore();
  const [chart, setChart] = useState<IChartApi | null>(null);
  const [rangeVersion, setRangeVersion] = useState(0);
  const [hover, setHover] = useState<FootprintHover | null>(null);
  const dragRef = useRef<"footprint" | "lob" | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  const onReady = useCallback((api: IChartApi | null) => setChart(api), []);

  // Redraw the footprint whenever the candle chart's time scale moves.
  useEffect(() => {
    if (!chart) return;
    const handler = () => setRangeVersion((v) => v + 1);
    chart.timeScale().subscribeVisibleLogicalRangeChange(handler);
    chart.timeScale().subscribeVisibleTimeRangeChange(handler);
    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(handler);
      chart.timeScale().unsubscribeVisibleTimeRangeChange(handler);
    };
  }, [chart]);

  /* ------------------------------------------------------------- resizing */

  useEffect(() => {
    const move = (event: MouseEvent) => {
      const kind = dragRef.current;
      const body = bodyRef.current;
      if (!kind || !body) return;
      const rect = body.getBoundingClientRect();
      if (kind === "footprint") {
        setLayout({ footprint: clamp(Math.round(rect.bottom - event.clientY), 90, Math.max(120, rect.height - 200)) });
      } else {
        setLayout({ lob: clamp(Math.round(rect.right - event.clientX), 210, Math.max(260, rect.width - 420)) });
      }
    };
    const up = () => {
      dragRef.current = null;
      document.body.style.cursor = "";
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
  }, [setLayout]);

  /* ----------------------------------------------------------- shortcuts */

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      switch (event.key) {
        case "f":
          setLayout({ footprintOpen: !layout.footprintOpen });
          break;
        case "o":
          setLayout({ lobOpen: !layout.lobOpen });
          break;
        case "i":
          setLayout({ inspectorOpen: !layout.inspectorOpen });
          break;
        case "r":
          reload();
          break;
        case "ArrowLeft":
          chart?.timeScale().scrollToPosition(-0.4, false);
          event.preventDefault();
          break;
        case "ArrowRight":
          chart?.timeScale().scrollToPosition(0.4, false);
          event.preventDefault();
          break;
        case "+":
        case "=":
          zoom(chart, 1.2);
          event.preventDefault();
          break;
        case "-":
          zoom(chart, 0.8);
          event.preventDefault();
          break;
        default: {
          const index = Number.parseInt(event.key, 10);
          if (index >= 1 && index <= TIMEFRAMES.length) setInterval(TIMEFRAMES[index - 1].seconds);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [chart, layout, reload, setInterval, setLayout]);

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", minHeight: 0 }}>
      <ChartToolbar />

      {error ? (
        <div className="note err" style={{ margin: "6px 8px" }}>
          {error}
          <button className="btn sm" style={{ marginLeft: 8 }} onClick={reload}>
            Retry
          </button>
        </div>
      ) : null}
      {notice ? (
        <div className="note warn" style={{ margin: "6px 8px" }}>
          {notice}
        </div>
      ) : null}

      <div ref={bodyRef} className={layout.lobOpen ? "split-h grow" : "grow"} style={{ minHeight: 0 }}>
        <div className="split-v grow" style={{ minWidth: 0 }}>
          <div className="pane grow" style={{ minHeight: 0 }}>
            <div className="pane-body">
              <CandleChart onReady={onReady} />
              {loading ? (
                <div
                  style={{
                    position: "absolute",
                    top: 8,
                    left: 8,
                    display: "flex",
                    gap: 6,
                    alignItems: "center",
                    background: "rgba(16,19,23,0.8)",
                    padding: "3px 7px",
                    fontSize: 10.5,
                    color: "var(--text-1)",
                    zIndex: 6,
                  }}
                >
                  <span className="spinner" /> loading {candles ? "window" : "data"}…
                </div>
              ) : null}
            </div>
          </div>

          {layout.footprintOpen ? (
            <>
              <div
                className="gutter-v"
                onMouseDown={() => {
                  dragRef.current = "footprint";
                  document.body.style.cursor = "row-resize";
                }}
              />
              <div className="pane" style={{ height: layout.footprint, flex: "0 0 auto" }}>
                <div className="pane-head">
                  <span className="title">Footprint</span>
                  <span className="faint">volume at price · aggressor split</span>
                  <div className="grow" />
                  <span className="faint">drag top edge to resize</span>
                </div>
                <div className="pane-body">
                  <FootprintPane chart={chart} rangeVersion={rangeVersion} onHover={setHover} />
                </div>
              </div>
            </>
          ) : null}

          {layout.inspectorOpen ? <DataInspector hover={hover} /> : null}
        </div>

        {layout.lobOpen ? (
          <>
            <div
              className="gutter-h"
              onMouseDown={() => {
                dragRef.current = "lob";
                document.body.style.cursor = "col-resize";
              }}
            />
            <div className="pane" style={{ width: layout.lob, flex: "0 0 auto" }}>
              <div className="pane-head">
                <span className="title">Order book</span>
                <span className="faint">20 levels</span>
              </div>
              <div className="pane-body">
                <LobPane />
              </div>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function zoom(chart: IChartApi | null, factor: number) {
  if (!chart) return;
  const range = chart.timeScale().getVisibleLogicalRange();
  if (!range) return;
  const mid = (range.from + range.to) / 2;
  const half = ((range.to - range.from) / 2) * factor;
  chart.timeScale().setVisibleLogicalRange({ from: mid - half, to: mid + half });
}
