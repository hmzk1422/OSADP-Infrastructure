import { fmt } from "../api";
import { useStore } from "../store";

export function StatusBar() {
  const { candles, source, selectedTs, interval, layout, book, footprint, error } = useStore();
  const bars = candles?.bars ?? [];

  return (
    <footer className="statusbar">
      <span>{source?.id ?? "no source"}</span>
      <span className="sep" />
      <span>tz UTC</span>
      <span className="sep" />
      <span>{bars.length} bars</span>
      <span className="sep" />
      <span>tf {interval}s</span>
      <span className="sep" />
      <span>
        src {candles?.source ?? "—"}
        {footprint ? ` · fp ${fmt.compact(footprint.bars.length)}` : ""}
      </span>
      <span className="sep" />
      <span>{selectedTs ? `sel ${fmt.dateTime(selectedTs)}` : "sel —"}</span>
      <span className="sep" />
      <span>book {book ? book.kind : "—"}</span>
      <div className="grow" />
      {error ? <span className="err">{error.slice(0, 90)}</span> : null}
      <span className="faint">
        {layout.footprintOpen ? "fp" : ""}
        {layout.lobOpen ? " lob" : ""}
        {layout.inspectorOpen ? " insp" : ""}
      </span>
      <span className="sep" />
      <span className="faint">1–8 tf · ←→ pan · +/− zoom · f/o/i panes · r reload</span>
    </footer>
  );
}
