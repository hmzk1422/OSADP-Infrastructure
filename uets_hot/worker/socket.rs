//! Shared length-prefixed Unix-domain worker transport.

use crate::core::feature::FeatureRow;

#[cfg(unix)]
use std::io;
#[cfg(unix)]
const MAX_FRAME: usize = 1 << 20;

pub enum WorkerEvent<'a> {
    Heartbeat,
    Frame(&'a [u8]),
}

pub trait Worker {
    fn handle_event(&mut self, event: WorkerEvent<'_>) -> Result<(), String>;
}

impl<F> Worker for F
where
    F: for<'a> FnMut(WorkerEvent<'a>) -> Result<(), String>,
{
    fn handle_event(&mut self, event: WorkerEvent<'_>) -> Result<(), String> {
        self(event)
    }
}

pub fn decode_feature_row(payload: &[u8]) -> Result<FeatureRow, String> {
    let text = std::str::from_utf8(payload)
        .map_err(|error| format!("frame payload is not UTF-8: {error}"))?;
    let mut row = FeatureRow::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        if let Ok(value) = value.parse::<f64>() {
            row.insert(name, value);
        } else {
            row.insert_missing(name);
        }
    }
    Ok(row)
}

#[cfg(unix)]
pub fn serve(socket_path: &str, mut worker: impl Worker) -> Result<(), String> {
    use std::io::Read;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
    use std::time::Duration;

    fn heartbeat_accept(
        listener: &UnixListener,
        worker: &mut impl Worker,
    ) -> Result<UnixStream, String> {
        loop {
            match listener.accept() {
                Ok((stream, _)) => return Ok(stream),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    worker.handle_event(WorkerEvent::Heartbeat)?;
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(error) => return Err(format!("accept strategy socket: {error}")),
            }
        }
    }

    fn read_exact_or_eof(
        stream: &mut UnixStream,
        output: &mut [u8],
        worker: &mut impl Worker,
    ) -> Result<bool, String> {
        let mut read = 0;
        while read < output.len() {
            match stream.read(&mut output[read..]) {
                Ok(0) if read == 0 => return Ok(false),
                Ok(0) => return Err("peer closed in the middle of a worker frame".into()),
                Ok(count) => read += count,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    worker.handle_event(WorkerEvent::Heartbeat)?;
                }
                Err(error) => return Err(format!("read strategy frame: {error}")),
            }
        }
        Ok(true)
    }

    let path = Path::new(socket_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create socket directory {}: {error}", parent.display()))?;
    }
    let _claim = crate::aggregator::cleanup::claim(path)
        .map_err(|error| format!("claim socket {socket_path}: {error}"))?;
    if matches!(_claim, crate::aggregator::cleanup::Claim::OwnedByLive(_)) {
        return Err(format!("socket {socket_path} is owned by a live process"));
    }

    let listener =
        UnixListener::bind(path).map_err(|error| format!("bind {socket_path}: {error}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| format!("set worker listener nonblocking: {error}"))?;

    loop {
        let mut stream = heartbeat_accept(&listener, &mut worker)?;
        stream
            .set_read_timeout(Some(Duration::from_secs(1)))
            .map_err(|error| format!("set worker socket read timeout: {error}"))?;

        loop {
            let mut length = [0; 4];
            if !read_exact_or_eof(&mut stream, &mut length, &mut worker)? {
                break;
            }
            let frame_len = u32::from_le_bytes(length) as usize;
            if frame_len > MAX_FRAME {
                return Err(format!("worker frame too large: {frame_len} > {MAX_FRAME}"));
            }

            let mut payload = vec![0; frame_len];
            if !read_exact_or_eof(&mut stream, &mut payload, &mut worker)? {
                break;
            }
            worker.handle_event(WorkerEvent::Frame(&payload))?;
        }
    }
}

#[cfg(not(unix))]
pub fn serve(_socket_path: &str, _worker: impl Worker) -> Result<(), String> {
    Err("Unix-domain strategy workers are supported only on Unix".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::io::Write;

    #[test]
    fn decodes_shared_market_row_payload() {
        let row = decode_feature_row(b"price:65000.5\nbid_price:64999.0\nbad:missing\n")
            .expect("valid UTF-8 row");
        assert_eq!(row.get("price"), Some(65000.5));
        assert_eq!(row.get("bid_price"), Some(64999.0));
        assert_eq!(row.get("bad"), None);
    }

    #[test]
    fn rejects_non_utf8_payload() {
        assert!(decode_feature_row(&[0xff]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn serves_length_prefixed_frames_to_a_strategy_handler() {
        use std::os::unix::net::UnixStream;
        use std::time::{Duration, Instant};

        let directory = tempfile::tempdir().expect("temporary socket directory");
        let socket_path = directory.path().join("strategy.sock");
        let server_path = socket_path.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            serve(
                server_path.to_str().expect("UTF-8 test path"),
                |event: WorkerEvent<'_>| match event {
                    WorkerEvent::Heartbeat => Ok(()),
                    WorkerEvent::Frame(frame) => {
                        sender.send(frame.to_vec()).expect("send frame to test");
                        Err("test handler complete".into())
                    }
                },
            )
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !socket_path.exists() {
            assert!(Instant::now() < deadline, "worker socket was not bound");
            assert!(!server.is_finished(), "worker server exited before binding");
            std::thread::sleep(Duration::from_millis(10));
        }

        let mut client = UnixStream::connect(&socket_path).expect("connect to worker");
        let payload = b"price:12.5";
        client
            .write_all(&(payload.len() as u32).to_le_bytes())
            .expect("write frame length");
        client.write_all(payload).expect("write frame body");
        assert_eq!(
            receiver
                .recv_timeout(Duration::from_secs(2))
                .expect("worker receives frame"),
            payload
        );
        assert_eq!(
            server.join().expect("worker thread"),
            Err("test handler complete".into())
        );
    }
}
