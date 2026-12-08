import { StatusBar } from "./components/StatusBar";
import { TopBar } from "./components/TopBar";
import { useStore } from "./store";
import { CenterView } from "./views/CenterView";
import { ChartWorkspace } from "./views/ChartWorkspace";
import { DataView } from "./views/DataView";
import { ResearchView } from "./views/ResearchView";
import { StrategyView } from "./views/StrategyView";

export default function App() {
  const { view } = useStore();

  return (
    <div className="app">
      <TopBar />
      <main className="workspace">
        {/* The chart stays mounted so its viewport survives navigation. */}
        <div style={{ height: "100%", display: view === "chart" ? "block" : "none" }}>
          <ChartWorkspace />
        </div>
        {view === "data" ? <DataView /> : null}
        {view === "strategy" ? <StrategyView /> : null}
        {view === "research" ? <ResearchView /> : null}
        {view === "center" ? <CenterView /> : null}
      </main>
      <StatusBar />
    </div>
  );
}
