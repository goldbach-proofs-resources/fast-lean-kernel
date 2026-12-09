#![forbid(unsafe_code)]

//! Bounded JSONL transport independent of the kernel and its checkpoint API.
//! Counters include every nonblank request, including protocol errors and stats.
//! Backend implementations own proof checking and rollback; backend panics are not
//! recovered (the release profile aborts on panic).

use std::io::{self, BufRead, Write};
use std::time::Instant;

pub const MAX_REQUEST_LINE_BYTES: usize = 1024 * 1024;
/// Maximum number of non-newline bytes drained for an oversized line before
/// aborting the stream with `io::ErrorKind::InvalidData` (prevents infinite-loop
/// CPU DoS on unbounded no-newline streams while still draining multi-MiB frames).
pub const MAX_OVERSIZED_LINE_DISCARD_BYTES: usize = 8 * MAX_REQUEST_LINE_BYTES;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckRequest {
    pub id: Option<String>,
    pub kproof: String,
    pub allowed_axioms: Option<Vec<String>>,
    pub roots: Option<Vec<String>>,
    pub threads: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckOutcome {
    Accepted,
    Rejected,
    Declined,
    Error,
}

impl CheckOutcome {
    fn label(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Declined => "declined",
            Self::Error => "error",
        }
    }

    fn exit_code(self) -> u8 {
        match self {
            Self::Accepted => 0,
            Self::Rejected => 1,
            Self::Declined | Self::Error => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResponse {
    pub outcome: CheckOutcome,
    pub decls: u64,
    pub elapsed_ms: u64,
    pub parse_ms: u64,
    pub used_axioms: Vec<String>,
    pub disallowed_axioms: Vec<String>,
    pub error: Option<String>,
}

impl CheckResponse {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            outcome: CheckOutcome::Error,
            decls: 0,
            elapsed_ms: 0,
            parse_ms: 0,
            used_axioms: Vec::new(),
            disallowed_axioms: Vec::new(),
            error: Some(message.into()),
        }
    }

    fn json(&self, id: Option<&str>) -> String {
        let mut output = format!(
            "{{\"ok\":{},\"outcome\":\"{}\",\"exit_code\":{},\"decls\":{},\"elapsed_ms\":{},\"parse_ms\":{},\"used_axioms\":{},\"disallowed_axioms\":{},\"error\":{}",
            self.outcome == CheckOutcome::Accepted,
            self.outcome.label(),
            self.outcome.exit_code(),
            self.decls,
            self.elapsed_ms,
            self.parse_ms,
            json_strings(&self.used_axioms),
            json_strings(&self.disallowed_axioms),
            self.error.as_deref().map(json_string).unwrap_or_else(|| "null".into()),
        );
        append_id(&mut output, id);
        output.push('}');
        output
    }
}

pub trait DaemonBackend {
    fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse;
    fn rollback_after_check(&mut self);
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DaemonSummary {
    pub requests: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub declined: u64,
    pub errors: u64,
    pub uptime_ms: u64,
}

enum Request {
    Invalid(Option<String>, &'static str),
    Ping(Option<String>),
    Stats(Option<String>),
    Shutdown(Option<String>),
    Check(CheckRequest),
}

fn append_id(output: &mut String, id: Option<&str>) {
    if let Some(id) = id {
        output.push_str(",\"id\":");
        output.push_str(&json_string(id));
    }
}

fn json_string(value: &str) -> String {
    use std::fmt::Write;
    let mut output = String::from("\"");
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            control if control <= '\u{1f}' => {
                write!(output, "\\u{:04x}", control as u32).expect("String write");
            }
            other => output.push(other),
        }
    }
    output.push('"');
    output
}

fn json_strings(values: &[String]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| json_string(value))
            .collect::<Vec<_>>()
            .join(",")
    )
}

struct Parser<'a> {
    input: &'a str,
    offset: usize,
}

type ParseResult<T> = Result<T, &'static str>;

impl<'a> Parser<'a> {
    fn whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.offset += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.offset).copied()
    }

    fn consume(&mut self, byte: u8) -> bool {
        self.whitespace();
        if self.peek() == Some(byte) {
            self.offset += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> ParseResult<()> {
        if self.consume(byte) {
            Ok(())
        } else {
            Err("unexpected JSON token")
        }
    }

    fn consume_null(&mut self) -> bool {
        self.whitespace();
        if self.input[self.offset..].starts_with("null") {
            self.offset += 4;
            true
        } else {
            false
        }
    }

    fn hex_quad(&mut self) -> ParseResult<u32> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = self
                .peek()
                .and_then(|byte| (byte as char).to_digit(16))
                .ok_or("invalid Unicode escape")?;
            value = (value << 4) | digit;
            self.offset += 1;
        }
        Ok(value)
    }

    fn string(&mut self) -> ParseResult<String> {
        self.expect(b'"')?;
        let mut value = String::new();
        loop {
            match self.peek().ok_or("unterminated string")? {
                b'"' => {
                    self.offset += 1;
                    return Ok(value);
                }
                b'\\' => {
                    self.offset += 1;
                    let escaped = self.peek().ok_or("unterminated escape")?;
                    self.offset += 1;
                    value.push(match escaped {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{08}',
                        b'f' => '\u{0c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut code = self.hex_quad()?;
                            if (0xd800..=0xdbff).contains(&code) {
                                if !self.input[self.offset..].starts_with("\\u") {
                                    return Err("missing low surrogate");
                                }
                                self.offset += 2;
                                let low = self.hex_quad()?;
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return Err("invalid low surrogate");
                                }
                                code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                            }
                            char::from_u32(code).ok_or("invalid Unicode scalar")?
                        }
                        _ => return Err("invalid string escape"),
                    });
                }
                0..=31 => return Err("unescaped control character"),
                _ => {
                    let character = self.input[self.offset..]
                        .chars()
                        .next()
                        .ok_or("invalid string")?;
                    self.offset += character.len_utf8();
                    value.push(character);
                }
            }
        }
    }

    fn strings(&mut self) -> ParseResult<Vec<String>> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        if self.consume(b']') {
            return Ok(values);
        }
        loop {
            values.push(self.string()?);
            if self.consume(b']') {
                return Ok(values);
            }
            self.expect(b',')?;
        }
    }

    fn threads(&mut self) -> ParseResult<usize> {
        self.whitespace();
        if !matches!(self.peek(), Some(b'1'..=b'9')) {
            return Err("threads must be a positive integer");
        }
        let mut value = 0usize;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add((digit - b'0') as usize))
                .ok_or("threads out of range")?;
            self.offset += 1;
        }
        Ok(value)
    }

    fn request(mut self) -> ParseResult<Request> {
        self.expect(b'{')?;
        let mut cmd = None;
        let mut request = CheckRequest {
            id: None,
            kproof: String::new(),
            allowed_axioms: None,
            roots: None,
            threads: None,
        };
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "cmd" => 1,
                    "id" => 2,
                    "kproof" => 4,
                    "allowed_axioms" => 8,
                    "roots" => 16,
                    "threads" => 32,
                    _ => return Err("unknown request field"),
                };
                if seen & bit != 0 {
                    return Err("duplicate request field");
                }
                seen |= bit;
                match key.as_str() {
                    "cmd" => cmd = Some(self.string()?),
                    "id" => request.id = Some(self.string()?),
                    "kproof" => request.kproof = self.string()?,
                    "allowed_axioms" => {
                        if !self.consume_null() {
                            request.allowed_axioms = Some(self.strings()?);
                        }
                    }
                    "roots" => {
                        if !self.consume_null() {
                            request.roots = Some(self.strings()?);
                        }
                    }
                    "threads" => {
                        if !self.consume_null() {
                            request.threads = Some(self.threads()?);
                        }
                    }
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        self.whitespace();
        if self.offset != self.input.len() {
            return Err("trailing JSON data");
        }
        const CONTROL_ALLOWED_FIELDS: u8 = 1 | 2; // "cmd" | "id"
        match cmd.as_deref() {
            Some("ping") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for ping command",
                    ));
                }
                Ok(Request::Ping(request.id))
            }
            Some("stats") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for stats command",
                    ));
                }
                Ok(Request::Stats(request.id))
            }
            Some("shutdown") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for shutdown command",
                    ));
                }
                Ok(Request::Shutdown(request.id))
            }
            Some("check") | None => {
                if request.kproof.is_empty() {
                    return Ok(Request::Invalid(
                        request.id,
                        "check requires nonempty kproof",
                    ));
                }
                Ok(Request::Check(request))
            }
            _ => Ok(Request::Invalid(request.id, "unknown command")),
        }
    }
}

fn read_line<R: BufRead>(reader: &mut R, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    let mut total_read = 0usize;
    loop {
        let buffer = match reader.fill_buf() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if buffer.is_empty() {
            return Ok(!line.is_empty());
        }
        let remaining = MAX_OVERSIZED_LINE_DISCARD_BYTES.saturating_sub(total_read);
        let scan_len = buffer.len().min(remaining.saturating_add(1));
        let window = &buffer[..scan_len];
        let newline = window.iter().position(|&byte| byte == b'\n');
        let length = newline.unwrap_or(window.len());
        let keep = length.min((MAX_REQUEST_LINE_BYTES + 1).saturating_sub(line.len()));
        line.extend_from_slice(&window[..keep]);
        reader.consume(length + usize::from(newline.is_some()));
        total_read = total_read.saturating_add(length);
        if newline.is_some() {
            return Ok(true);
        }
        if total_read > MAX_OVERSIZED_LINE_DISCARD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request line without newline exceeds maximum discard limit",
            ));
        }
    }
}

/// Serve until shutdown, EOF, or an I/O failure. Every returned backend result
/// is rolled back before output, including when writing or flushing fails.
/// The byte limit excludes LF; an optional CR counts towards the limit.
/// Optional check fields (`allowed_axioms`, `roots`, `threads`) accept explicit
/// JSON `null` as omitted; `id` must be a JSON string when present.
/// IDs are echoed after successful field parsing, including command validation
/// errors. Malformed JSON or invalid field schemas do not have a trusted ID.
pub fn serve_stdio<R: BufRead, W: Write, B: DaemonBackend>(
    mut reader: R,
    writer: &mut W,
    backend: &mut B,
) -> io::Result<DaemonSummary> {
    let started = Instant::now();
    let mut summary = DaemonSummary::default();
    let mut line = Vec::new();
    while read_line(&mut reader, &mut line)? {
        if line.len() <= MAX_REQUEST_LINE_BYTES
            && line.iter().all(|byte| matches!(byte, b' ' | b'\t' | b'\r'))
        {
            continue;
        }
        summary.requests += 1;
        summary.uptime_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let request = if line.len() > MAX_REQUEST_LINE_BYTES {
            Err("request line exceeds 1 MiB")
        } else {
            std::str::from_utf8(&line)
                .map_err(|_| "invalid UTF-8")
                .and_then(|input| Parser { input, offset: 0 }.request())
        };
        let mut shutdown = false;
        let response = match request {
            Ok(Request::Invalid(id, error)) => {
                summary.errors += 1;
                CheckResponse::error(error).json(id.as_deref())
            }
            Ok(Request::Check(request)) => {
                let response = backend.check_kproof(&request);
                backend.rollback_after_check();
                match response.outcome {
                    CheckOutcome::Accepted => summary.accepted += 1,
                    CheckOutcome::Rejected => summary.rejected += 1,
                    CheckOutcome::Declined => summary.declined += 1,
                    CheckOutcome::Error => summary.errors += 1,
                }
                response.json(request.id.as_deref())
            }
            Ok(Request::Ping(id)) => {
                let mut output =
                    String::from("{\"ok\":true,\"cmd\":\"ping\",\"version\":\"kproof-daemon-v1\"");
                append_id(&mut output, id.as_deref());
                output.push('}');
                output
            }
            Ok(Request::Stats(id)) => {
                let mut output = format!(
                    "{{\"ok\":true,\"cmd\":\"stats\",\"requests\":{},\"accepted\":{},\"rejected\":{},\"declined\":{},\"errors\":{},\"uptime_ms\":{}",
                    summary.requests, summary.accepted, summary.rejected, summary.declined, summary.errors, summary.uptime_ms,
                );
                append_id(&mut output, id.as_deref());
                output.push('}');
                output
            }
            Ok(Request::Shutdown(id)) => {
                shutdown = true;
                let mut output = String::from("{\"ok\":true,\"cmd\":\"shutdown\"");
                append_id(&mut output, id.as_deref());
                output.push('}');
                output
            }
            Err(error) => {
                summary.errors += 1;
                CheckResponse::error(error).json(None)
            }
        };
        writer.write_all(response.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        if shutdown {
            break;
        }
    }
    summary.uptime_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[derive(Default)]
    struct DummyBackend {
        seen: Vec<CheckRequest>,
    }

    impl DaemonBackend for DummyBackend {
        fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse {
            self.seen.push(req.clone());
            CheckResponse {
                outcome: CheckOutcome::Accepted,
                decls: 1,
                elapsed_ms: 0,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                error: None,
            }
        }
        fn rollback_after_check(&mut self) {}
    }

    #[test]
    fn control_commands_reject_extraneous_fields_and_preserve_id() {
        for (cmd, field) in [
            ("ping", "\"kproof\":\"a.kproof\""),
            ("ping", "\"roots\":null"),
            ("stats", "\"threads\":1"),
            ("stats", "\"allowed_axioms\":[]"),
            ("shutdown", "\"kproof\":\"a.kproof\""),
            ("shutdown", "\"roots\":[\"True\"]"),
        ] {
            let input =
                format!("{{\"cmd\":\"{cmd}\",\"id\":\"req1\",{field}}}\n{{\"cmd\":\"ping\"}}\n");
            let mut out = Vec::new();
            let mut backend = DummyBackend::default();
            let summary = serve_stdio(Cursor::new(input.as_bytes()), &mut out, &mut backend)
                .expect("serve_stdio");
            assert_eq!(summary.requests, 2, "cmd={cmd} field={field}");
            assert_eq!(summary.errors, 1, "cmd={cmd} field={field}");
            assert!(backend.seen.is_empty());
            let text = String::from_utf8(out).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 2, "cmd={cmd} field={field} out={text}");
            assert!(lines[0].contains("\"outcome\":\"error\""));
            assert!(lines[0].contains("\"id\":\"req1\""));
            assert!(lines[1].contains("\"cmd\":\"ping\""));
        }
    }

    #[test]
    fn explicit_null_accepted_for_optional_check_fields() {
        let input = br#"{"id":"n1","kproof":"ok.kproof","allowed_axioms":null,"roots":null,"threads":null}"#;
        let mut out = Vec::new();
        let mut backend = DummyBackend::default();
        let summary = serve_stdio(Cursor::new(&input[..]), &mut out, &mut backend).unwrap();
        assert_eq!(summary.accepted, 1);
        assert_eq!(backend.seen.len(), 1);
        assert_eq!(
            backend.seen[0],
            CheckRequest {
                id: Some("n1".into()),
                kproof: "ok.kproof".into(),
                allowed_axioms: None,
                roots: None,
                threads: None,
            }
        );
        // Trailing characters after `null` must still be rejected.
        let mut out2 = Vec::new();
        let mut backend2 = DummyBackend::default();
        let bad = serve_stdio(
            Cursor::new(br#"{"kproof":"ok.kproof","roots":nullx}"#.as_slice()),
            &mut out2,
            &mut backend2,
        )
        .unwrap();
        assert_eq!(bad.errors, 1);
        assert!(backend2.seen.is_empty());
    }

    #[test]
    fn unbounded_no_newline_stream_stops_at_discard_cap() {
        // Truly infinite stream of 'x' with zero newlines must terminate promptly!
        let mut out = Vec::new();
        let mut backend = DummyBackend::default();
        let reader = BufReader::with_capacity(4096, io::repeat(b'x'));
        let err = serve_stdio(reader, &mut out, &mut backend)
            .expect_err("unbounded stream must return InvalidData");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(backend.seen.is_empty());
        assert!(out.is_empty());

        // Exact boundary: `MAX_OVERSIZED_LINE_DISCARD_BYTES` non-newline bytes followed by LF
        // still drains cleanly and recovers for the next valid request.
        let mut exact = vec![b'x'; MAX_OVERSIZED_LINE_DISCARD_BYTES];
        exact.extend_from_slice(b"\n{\"cmd\":\"ping\"}\n");
        let mut out_ok = Vec::new();
        let summary = serve_stdio(
            BufReader::with_capacity(8192, Cursor::new(exact)),
            &mut out_ok,
            &mut backend,
        )
        .expect("exact discard boundary should recover");
        assert_eq!((summary.requests, summary.errors), (2, 1));
    }
}
