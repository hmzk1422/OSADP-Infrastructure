# sodom_frontend

Desktop market-data terminal for SODOM. Tauri 2 shell + React 19 + TypeScript,
with `lightweight-charts` for the candlestick pane and hand-drawn canvases for the
footprint and depth views (the library has no footprint primitive).

## Run

```bash
# 1. backend (separate process; the Tauri shell also starts it)
venv/Scripts/python.exe -m sodom_backend      # http://127.0.0.1:8787

# 2a. browser dev
cd sodom_frontend && npm install && npm run dev      # http://localhost:5173

# 2b. desktop
cd sodom_frontend && npm run desktop                 # tauri dev
```

`npm run build` typechecks (`tsc --noEmit`) then builds `dist/`. The Tauri
release build also requires the Rust toolchain and WebView2.

The API base defaults to the same origin (Vite proxies `/api` to `127.0.0.1:8787`).
Override with `VITE_SODOM_API=http://127.0.0.1:8787` when serving the bundle from
elsewhere.

## Layout

```
src/
  api.ts                 typed client + formatting; one shape per backend response
  store.tsx              source/window/selection state, window auto-extension
  App.tsx                shell: navbar → workspace → status bar
  components/
    TopBar.tsx           navbar (Chart, Strategy, Research, Data, Center) + health pills
    ChartToolbar.tsx     source selector, timeframes, window navigation, pane toggles
    CandleChart.tsx      lightweight-charts candles + volume; publishes crosshair time
    FootprintPane.tsx    canvas footprint, x-synced to the candle time scale
    LobPane.tsx          book ladder + top-of-book history strip
    DataInspector.tsx    raw trades and unmodified source row for the selection
    StatusBar.tsx        source, timeframe, selection, shortcuts
    Modal.tsx
  views/
    ChartWorkspace.tsx   resizable panes, keyboard shortcuts, layout persistence
    StrategyView.tsx     registry, create dialog, archival, bundle viewer
    ResearchView.tsx     stress-test dialog, experiment list, memory/log tracking
    DataView.tsx         market datasets, live sessions, playback studies
    CenterView.tsx       components, processes, resources, logs
```

## Interaction

| input | action |
|---|---|
| wheel / drag | zoom / pan (candle chart) |
| hover | crosshair → book + inspector follow the timestamp |
| `1`–`8` | timeframe 1s … 4h |
| `←` `→` | pan |
| `+` `-` | zoom |
| `f` `o` `i` | toggle footprint / book / inspector |
| `r` | reload the window |

Pane sizes, toggles and the timeframe persist in `localStorage` (`sodom.layout.v1`).
Panning near either edge of the loaded buffer loads the neighbouring window.

## Honest limits (shown in the UI, not hidden)

* The book pane says **unavailable** when no reconstructed `book_state` exists for
  the timestamp, and offers a clearly-labelled traded-volume profile instead of a
  fabricated ladder.
* Playback rows are results-only; "Load into chart" is disabled with the reason.
* Live sessions report store layout; the chart source is marked unavailable.
* Stress-test parameters the engine ignores are listed as unsupported rather than
  accepted silently.

See `sodom_backend/INTEGRATION.md` for the UETS-side changes these limits imply.
