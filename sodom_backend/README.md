# sodom_backend

SODOM application backend. It sits between the desktop frontend and the
existing UETS infrastructure and is responsible for **presentation-ready
normalisation only** — no strategy execution and no duplicated computation.

```
frontend (sodom_frontend, Tauri/React)
        │  HTTP/JSON  (127.0.0.1, loopback only)
        ▼
sodom_backend (this package)          ← application logic, normalisation, job tracking
        │  subprocess / file reads
        ▼
UETS: uets_db (parquet + RocksDB stores), uets_hot (dev_test / lob_replay), uets_tools (UETSC)
```

## Running

```bash
# from the repository root
venv/Scripts/python.exe -m sodom_backend          # http://127.0.0.1:8787
# or
venv/Scripts/python.exe sodom_backend/main.py --port 8787
```

Environment overrides:

| variable | default | meaning |
|---|---|---|
| `SODOM_ROOT` | repository root | UETS root used for every path |
| `SODOM_DB_ROOT` | `<root>/uets_db` | UETS_DB root |
| `SODOM_HOST` / `SODOM_PORT` | `127.0.0.1` / `8787` | bind address (loopback by default) |
| `SODOM_STATE_DIR` | `sodom_backend/.state` | strategy registry, experiments, logs |
| `SODOM_PYTHON` | `<root>/venv/Scripts/python.exe` | interpreter used for UETSC |
| `SODOM_CARGO` | `cargo` | cargo used to launch UETSH |
| `SODOM_LOB_REPLAY` | `<root>/uets_tools/target/debug/lob_replay[.exe]` | canonical LOB replay binary |

UETS is treated as **read-only**. The only paths this backend writes are its own
state directory and UETS' own output locations (`uets_db/playback/`,
`uets_hot/config/` via a backup/restore window) when the user explicitly
launches an experiment.

## Data sources

Only sources that exist on disk are listed. See `sodom_backend/INTEGRATION.md` for the
full schema notes, and `sodom_frontend/README.md` for the required UETS-side
changes (none are made by SODOM).
