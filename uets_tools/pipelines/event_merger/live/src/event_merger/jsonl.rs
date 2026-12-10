//! Append-only JSON Lines sink for full canonical event_merger rows.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use super::merger::{CanonicalRow, Merger};
use super::row::{FieldWriter, FIELD_COUNT};

#[derive(Debug)]
pub enum JsonlError {
    Io(std::io::Error),
    FieldCountMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for JsonlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "JSONL I/O error: {error}"),
            Self::FieldCountMismatch { expected, got } => write!(
                f,
                "row has {got} fields but the schema has {expected}; refusing to write it"
            ),
        }
    }
}

impl std::error::Error for JsonlError {}
impl From<std::io::Error> for JsonlError {
    fn from(error: std::io::Error) -> Self { Self::Io(error) }
}

/// Append-only JSONL writer. Every output line is an object with all 128
/// event_merger columns; absent values are JSON nulls.
pub struct JsonlRecorder {
    out: BufWriter<File>,
    writer: FieldWriter,
    path: PathBuf,
    rows_written: u64,
    rows_since_flush: u64,
    flush_every: u64,
    appended: bool,
}

impl JsonlRecorder {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, JsonlError> {
        Self::open(path, false)
    }

    pub fn append(path: impl AsRef<Path>) -> Result<Self, JsonlError> {
        Self::open(path, true)
    }

    fn open(path: impl AsRef<Path>, append: bool) -> Result<Self, JsonlError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let existed = path.exists();
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(&path)?;
        Ok(Self {
            out: BufWriter::new(file),
            writer: FieldWriter::new(FIELD_COUNT),
            path,
            rows_written: 0,
            rows_since_flush: 0,
            flush_every: 256,
            appended: append && existed,
        })
    }

    pub fn flush_every(mut self, n: u64) -> Self {
        self.flush_every = n.max(1);
        self
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn rows_written(&self) -> u64 { self.rows_written }
    pub fn is_appending(&self) -> bool { self.appended }

    pub fn write_row(
        &mut self,
        merger: &mut Merger,
        row: &CanonicalRow,
    ) -> Result<usize, JsonlError> {
        if merger.write_fields(row, &mut self.writer).is_none() {
            return Err(JsonlError::FieldCountMismatch { expected: FIELD_COUNT, got: 0 });
        }
        let line = self.writer.take_row();
        self.out.write_all(line.as_bytes())?;
        self.rows_written += 1;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= self.flush_every {
            self.out.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(line.len())
    }

    pub fn flush(&mut self) -> Result<(), JsonlError> {
        self.out.flush()?;
        self.rows_since_flush = 0;
        Ok(())
    }
}

impl Drop for JsonlRecorder {
    fn drop(&mut self) { let _ = self.out.flush(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BookSnapshot, MarketEvent, DEFAULT_LEVELS};

    fn path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("eml_jsonl_{name}_{}.jsonl", std::process::id()))
    }
    fn seed() -> MarketEvent {
        MarketEvent::Snapshot(BookSnapshot {
            last_update_id: 100,
            bids: (0..20).map(|i| (99.0 - i as f64, 1.0 + i as f64)).collect(),
            asks: (0..20).map(|i| (101.0 + i as f64, 1.0 + i as f64)).collect(),
        })
    }

    #[test]
    fn writes_full_canonical_rows_as_jsonl_without_a_header() {
        let path = path("full");
        let mut recorder = JsonlRecorder::create(&path).unwrap();
        let mut merger = Merger::new(DEFAULT_LEVELS);
        let (row, _) = merger.merge_event(seed());
        recorder.write_row(&mut merger, &row).unwrap();
        recorder.flush().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(value.as_object().unwrap().len(), FIELD_COUNT);
        assert_eq!(value["event_type"], "LOB");
        assert_eq!(value["book_state__best_bid_price"], 99.0);
        assert_eq!(value["book_state__best_ask_price"], 101.0);
        assert!(text.starts_with('{'));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn append_mode_adds_json_rows_without_a_header() {
        let path = path("append");
        for append in [false, true] {
            let mut recorder = if append { JsonlRecorder::append(&path).unwrap() } else { JsonlRecorder::create(&path).unwrap() };
            let mut merger = Merger::new(DEFAULT_LEVELS);
            let (row, _) = merger.merge_event(seed());
            recorder.write_row(&mut merger, &row).unwrap();
            recorder.flush().unwrap();
        }
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.lines().all(|line| serde_json::from_str::<serde_json::Value>(line).is_ok()));
        let _ = std::fs::remove_file(path);
    }
}
