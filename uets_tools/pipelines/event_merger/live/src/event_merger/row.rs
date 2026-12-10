//! `row.rs` â€” the canonical 128-field row and its JSON object encoding.
//!
//! Column order and names are byte-compatible with the historical output
//! (`event_merger/merger/writer.rs::state_fields`), so a live capture and a
//! historical merge can be read by the same feature code.
//!
//! Sparsity is the point: absent values remain explicit JSON nulls and one
//! buffer is reused for every row.

use std::sync::OnceLock;

/// Band labels in emission order: -5..-1 then 1..5 (0 is excluded).
const BAND_LABELS: [&str; 10] = ["-5", "-4", "-3", "-2", "-1", "1", "2", "3", "4", "5"];

/// Number of columns per row. Guards against silently misaligned output.
pub const FIELD_COUNT: usize = 128;

/// The 128 column names, in emission order. Built once; not a hot path.
pub fn schema() -> &'static [&'static str] {
    static LEAKED: OnceLock<&'static [&'static str]> = OnceLock::new();
    LEAKED.get_or_init(|| Box::leak(build_schema().into_boxed_slice()))
}

fn intern(value: String) -> &'static str {
    Box::leak(value.into_boxed_str())
}

fn build_schema() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::with_capacity(FIELD_COUNT);
    names.extend([
        "timestamp",
        "event_type",
        "event_sequence",
        "lob__event_time",
        "lob__final_update_id",
        "book_state__best_bid_price",
        "book_state__best_bid_qty",
        "book_state__best_ask_price",
        "book_state__best_ask_qty",
    ]);
    // Levels 2..=20, four columns each = 76.
    for level in 2..=20 {
        names.push(intern(format!("book_state__bid_price_{level}")));
        names.push(intern(format!("book_state__bid_qty_{level}")));
        names.push(intern(format!("book_state__ask_price_{level}")));
        names.push(intern(format!("book_state__ask_qty_{level}")));
    }
    names.extend([
        "agg__agg_trade_id",
        "agg__price",
        "agg__quantity",
        "agg__qty",
        "agg__first_trade_id",
        "agg__last_trade_id",
        "agg__transact_time",
        "agg__is_buyer_maker",
        "depth__timestamp",
        "depth__percentage",
        "depth__depth",
        "depth__notional",
    ]);
    for band in BAND_LABELS {
        names.push(intern(format!("depth_state__{band}")));
    }
    for band in BAND_LABELS {
        names.push(intern(format!("depth_state__notional_{band}")));
    }
    names.extend([
        "source_agg__agg_trade_id",
        "source_agg__price",
        "source_agg__quantity",
        "source_agg__first_trade_id",
        "source_agg__last_trade_id",
        "source_agg__transact_time",
        "source_agg__is_buyer_maker",
        "source_depth__timestamp",
        "source_depth__percentage",
        "source_depth__depth",
        "source_depth__notional",
    ]);
    names
}

/// Reusable writer for full canonical JSON objects.
///
/// The buffer is owned here and cleared per row, so steady-state emission does
/// no allocator work: a null field costs one separator, a populated field is
/// formatted in place.
pub struct FieldWriter {
    buf: String,
    fields: usize,
    expected: usize,
}

impl FieldWriter {
    pub fn new(expected_fields: usize) -> Self {
        Self {
            // One merged row is a few KB; reserve once to avoid regrowth.
            buf: String::with_capacity(4096),
            fields: 0,
            expected: expected_fields,
        }
    }

    /// Begin a row, writing the common leading fields.
    ///
    /// `timestamp` is epoch **nanoseconds**, matching the historical column.
    pub fn begin_row(&mut self, timestamp_ns: i64, event_type: &str, sequence: u64) {
        self.buf.clear();
        self.fields = 0;
        self.buf.push('{');
        self.push_i64(timestamp_ns);
        self.push_str(event_type);
        self.push_u64(sequence);
    }

    /// Emit an explicitly empty field.
    pub fn push_null(&mut self) {
        self.push_raw("null");
    }

    pub fn push_opt_i64(&mut self, value: Option<i64>) {
        match value {
            Some(v) => self.push_i64(v),
            None => self.push_null(),
        }
    }

    pub fn push_opt_u64(&mut self, value: Option<u64>) {
        match value {
            Some(v) => self.push_u64(v),
            None => self.push_null(),
        }
    }

    pub fn push_opt_f64(&mut self, value: Option<f64>) {
        match value {
            // JSON has no non-finite number representation; keep it missing.
            Some(v) if v.is_finite() => self.push_f64(v),
            _ => self.push_null(),
        }
    }

    pub fn push_opt_bool(&mut self, value: Option<bool>) {
        match value {
            Some(v) => self.push_raw(if v { "true" } else { "false" }),
            None => self.push_null(),
        }
    }

    /// Number of fields written to the row currently in the buffer.
    pub fn field_count(&self) -> usize {
        self.fields
    }

    /// Take the object currently buffered and clear the buffer.
    ///
    /// Lets a caller assemble several encoded lines before writing them out,
    /// which keeps the syscall count low without exposing the buffer.
    pub fn take_row(&mut self) -> String {
        self.fields = 0;
        std::mem::take(&mut self.buf)
    }

    /// Finish the row and return the encoded line (newline included).
    ///
    /// Returns `None` when the field count does not match the schema, which
    /// would silently shift every downstream column.
    pub fn finish_row(&mut self) -> Option<&str> {
        if self.fields != self.expected {
            return None;
        }
        self.buf.push_str("}\n");
        Some(&self.buf)
    }

    fn push_i64(&mut self, value: i64) {
        self.push_raw(&value.to_string());
    }

    fn push_u64(&mut self, value: u64) {
        self.push_raw(&value.to_string());
    }

    fn push_f64(&mut self, value: f64) {
        let number = serde_json::Number::from_f64(value).expect("finite f64");
        self.push_raw(&number.to_string());
    }

    fn push_str(&mut self, value: &str) {
        self.push_raw(&serde_json::to_string(value).expect("string serializes"));
    }

    fn push_raw(&mut self, value: &str) {
        if self.fields > 0 {
            self.buf.push(',');
        }
        let key = schema()[self.fields];
        self.buf.push_str(&serde_json::to_string(key).expect("schema key serializes"));
        self.buf.push(':');
        self.buf.push_str(value);
        self.fields += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_has_128_unique_columns_in_order() {
        let names = schema();
        assert_eq!(names.len(), FIELD_COUNT);
        assert_eq!(names[0], "timestamp");
        assert_eq!(names[1], "event_type");
        assert_eq!(names[2], "event_sequence");
        assert_eq!(names[3], "lob__event_time");
        assert_eq!(names[4], "lob__final_update_id");
        assert_eq!(names[5], "book_state__best_bid_price");
        assert_eq!(names[9], "book_state__bid_price_2");
        // 5 common + 4 best-of-book + 19 levels x 4 == 85.
        assert_eq!(names[85], "agg__agg_trade_id");
        assert_eq!(names[93], "depth__timestamp");
        assert_eq!(names[97], "depth_state__-5");
        assert_eq!(names[107], "depth_state__notional_-5");
        assert_eq!(names[117], "source_agg__agg_trade_id");
        assert_eq!(names[127], "source_depth__notional");
        let unique: std::collections::HashSet<&&str> = names.iter().collect();
        assert_eq!(unique.len(), FIELD_COUNT);
    }

    #[test]
    fn writer_emits_one_field_per_column() {
        let mut w = FieldWriter::new(FIELD_COUNT);
        w.begin_row(1_751_245_200_083_000_000, "LOB", 1);
        while w.field_count() < FIELD_COUNT {
            w.push_null();
        }
        let line = w.finish_row().expect("field count matches schema");
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(value.as_object().unwrap().len(), FIELD_COUNT);
    }

    #[test]
    fn wrong_field_count_is_rejected() {
        let mut w = FieldWriter::new(FIELD_COUNT);
        w.begin_row(0, "LOB", 0);
        w.push_null();
        assert!(w.finish_row().is_none(), "short row must not be emitted");
    }

    #[test]
    fn non_finite_numbers_become_empty_fields() {
        // begin_row emits 3 fields (timestamp, event_type, sequence).
        let mut w = FieldWriter::new(6);
        w.begin_row(0, "LOB", 0);
        w.push_opt_f64(Some(f64::NAN));
        w.push_opt_f64(Some(1.5));
        w.push_opt_f64(Some(f64::INFINITY));
        let line = w.finish_row().expect("field count matches");
        assert_eq!(line, "{\"timestamp\":0,\"event_type\":\"LOB\",\"event_sequence\":0,\"lob__event_time\":null,\"lob__final_update_id\":1.5,\"book_state__best_bid_price\":null}\n");
    }

    #[test]
    fn nulls_are_empty_not_zero() {
        // begin_row emits 3 fields; 3 more nulls makes 6.
        let mut w = FieldWriter::new(6);
        w.begin_row(0, "TRADE", 0);
        w.push_null();
        w.push_null();
        w.push_null();
        let line = w.finish_row().expect("ok");
        // The guard that keeps a fabricated 0.0 out of absent liquidity.
        assert_eq!(line, "{\"timestamp\":0,\"event_type\":\"TRADE\",\"event_sequence\":0,\"lob__event_time\":null,\"lob__final_update_id\":null,\"book_state__best_bid_price\":null}\n");
    }
}
