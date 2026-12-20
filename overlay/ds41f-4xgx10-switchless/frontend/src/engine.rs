//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, VERSION};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    pages: Option<crate::native_vision::Pages>,
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    generation_tokens: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            generation_tokens: AtomicU64::new(0),
            info,
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    pub(crate) fn generation_tokens(&self) -> u64 {
        self.inner.generation_tokens.load(Ordering::Relaxed)
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        self.submit_pages(s, None)
    }

    pub(crate) fn submit_pages(&self, mut s: Submit, pages: Option<crate::native_vision::Pages>)
        -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        let count = s.images.as_ref().and_then(|b| b.get(..4))
            .map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
        if (count & crate::native_vision::PAGE_FLAG != 0) != pages.is_some()
            || pages.as_ref().is_some_and(|v| v.is_empty() || Some(v.len()) != crate::native_vision::count(count).ok()) {
            return Err("vision sources do not match request".into());
        }
        let req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        s.req_id = req_id;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 };
        // Encode the submit frame (including large prompts and image row buffers) before locking
        // `conn`, so encoding never blocks incoming token dispatch for other active sessions.
        let encoded = Frame::Submit(s).encode();
        let (tx, rx) = mpsc::unbounded_channel();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        c.pending.insert(req_id, Pending { tx, n_top, pages });
        if wtx.send(encoded).is_err() {
            c.pending.remove(&req_id);
            return Err("engine not connected".into());
        }
        Ok((req_id, rx))
    }

    pub fn cancel(&self, req_id: u64) {
        let pages = {
            let mut c = self.inner.conn.lock().unwrap();
            if let Some(tx) = &c.tx { let _ = tx.send(Frame::Cancel { req_id }.encode()); }
            c.pending.get_mut(&req_id).and_then(|p| p.pages.take())
        };
        drop(pages);
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    fn send(&self, f: Frame) {
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(f.encode());
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
    let (ty, p) = read_frame(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    inner.conn.lock().unwrap().tx = Some(tx);
    inner.info.send_replace(Some(hello));
    let writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    // Rank 0 requests one image at a time. Leave room for an already cancelled worker.
    let permits = Arc::new(tokio::sync::Semaphore::new(2));
    let result = loop {
        let (ty, p) = match read_frame(&mut rd).await {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::VisionNeed { req_id, ticket, index }) => {
                let (source, reply) = {
                    let c = inner.conn.lock().unwrap();
                    let Some(p) = c.pending.get(&req_id) else { continue };
                    let Some(pages) = &p.pages else { continue };
                    (pages.get(index as usize).cloned(), c.tx.clone().unwrap())
                };
                let owner = Arc::downgrade(inner);
                let permit = permits.clone().try_acquire_owned();
                tokio::spawn(async move {
                    use crate::protocol::vision_supply;
                    let failure = || vision_supply(req_id, ticket, index, None);
                    let bytes = match (source, permit) {
                        (Some(img), Ok(permit)) => tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            vision_supply(req_id, ticket, index, img.patches().ok().as_deref())
                        }).await.unwrap_or_else(|_| failure()),
                        _ => failure(),
                    };
                    if let Some(owner) = owner.upgrade() {
                        let c = owner.conn.lock().unwrap();
                        if c.pending.get(&req_id).is_some_and(|p| p.pages.is_some()) {
                            let _ = reply.send(bytes);
                        }
                    }
                });
            }
            Ok(Frame::Tokens(t)) => {
                // The engine has already generated these IDs even if the HTTP request stops reading.
                inner.generation_tokens.fetch_add(t.ids.len() as u64, Ordering::Relaxed);
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(d)) => {
                let p = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                if let Some(p) = p {
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn test_connection() -> (EngineClient, UnixStream, tokio::task::JoinHandle<Result<(), String>>) {
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path: PathBuf::new(),
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            generation_tokens: AtomicU64::new(0),
            info,
        });
        let client = EngineClient { inner: inner.clone() };
        let task = tokio::spawn(async move { connection(&inner, socket).await });
        let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
        assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Hello { version: VERSION }));
        let hello = Frame::HelloEngine(HelloEngine { version: VERSION, max_context: 128, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into() });
        peer.write_all(&hello.encode()).await.unwrap();
        assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());
        (client, peer, task)
    }

    fn submit(session_id: u64) -> Submit {
        Submit {
            req_id: 0,
            session_id,
            base_session_id: 0,
            seed: 0,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 9,
            flags: 0,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt: vec![4],
            images: None,
            prediction: Vec::new(),
        }
    }

    #[tokio::test]
    async fn demand_load_and_release_sources() {
        use crate::{native_vision, protocol::FLAG_IMAGES, vision::IMAGE_TOKEN_ID};
        use base64::{engine::general_purpose::STANDARD, Engine};
        use image::ImageEncoder;
        tokio::time::timeout(Duration::from_secs(8), async {
            let (client, mut peer, task) = test_connection().await;
            let mut png = Vec::new();
            image::codecs::png::PngEncoder::new(&mut png)
                .write_image(&[72,43,23], 1, 1, image::ExtendedColorType::Rgb8).unwrap();
            let record = serde_json::json!({"data": STANDARD.encode(png)});
            let (desc, sources) = native_vision::prepare_mode(&[record.clone(), record], 2200, true).await.unwrap();
            let pages = sources.unwrap();
            assert!(Arc::ptr_eq(&pages[0], &pages[1]));
            let weak = Arc::downgrade(&pages[0]);
            let rows = desc.rows[0];
            let mut s = submit(8);
            s.prompt = vec![IMAGE_TOKEN_ID; 2 * rows as usize];
            s.flags = FLAG_IMAGES;
            s.images = Some(native_vision::payload(&[0, rows], desc, true));
            let (req_id, _events) = client.submit_pages(s, Some(pages)).unwrap();
            let (ty, part) = read_frame(&mut peer).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &part, |_| 0).unwrap(), Frame::Submit(_)));
            let need = |ticket, index| Frame::VisionNeed { req_id, ticket, index }.encode();
            for (ticket, index, status) in [(7, 1, 0u32), (8, 2, 1)] {
                peer.write_all(&need(ticket, index)).await.unwrap();
                let (ty, body) = read_frame(&mut peer).await.unwrap().unwrap();
                assert_eq!(ty, 0x08);
                assert_eq!(&body[..20], &need(ticket, index)[8..28]);
                assert_eq!(body[20..24], status.to_le_bytes());
                if status == 0 {
                    assert_eq!(body.len(), 24 + weak.upgrade().unwrap().patches().unwrap().len() * 2);
                }
            }
            client.cancel(req_id);
            assert!(weak.upgrade().is_none());
            let (ty, body) = read_frame(&mut peer).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &body, |_| 0).unwrap(), Frame::Cancel { .. }));
            peer.write_all(&need(9, 0)).await.unwrap();
            drop(peer);
            task.await.unwrap().unwrap();
        }).await.expect("paged vision socket exchange timed out");
    }

    #[tokio::test]
    async fn generation_counts_tokens_before_delivery_and_after_receiver_drop() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let (client, mut peer, task) = test_connection().await;
            let (request, pending) = client.submit(submit(1)).unwrap();
            let (marker, mut marker_events) = client.submit(submit(2)).unwrap();
            for req_id in [request, marker] {
                let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
                assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Submit(s) if s.req_id == req_id));
            }

            let tokens = |ids| Frame::Tokens(Tokens { req_id: request, ids, logprobs: None, top: None }).encode();
            peer.write_all(&tokens(vec![5, 6, 7])).await.unwrap();
            // DONE for a second request proves the real reader processed the earlier TOKENS frame.
            let done = Frame::Done(Done {
                req_id: marker, reason: DoneReason::Cancelled, prompt_tokens: 1, cached_tokens: 0,
                completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(),
            });
            peer.write_all(&done.encode()).await.unwrap();
            assert!(matches!(marker_events.recv().await, Some(Event::Done(d)) if d.req_id == marker));
            assert_eq!(pending.len(), 1, "the first tokens are still buffered for the HTTP request");
            assert_eq!(client.generation_tokens(), 3, "decoded tokens count before HTTP delivery");

            drop(pending);
            peer.write_all(&tokens(vec![8, 9])).await.unwrap();
            drop(peer);
            task.await.unwrap().unwrap();
            assert_eq!(client.generation_tokens(), 5, "decoded tokens count after the HTTP request drops");
        }).await.expect("rank-zero exchange timed out");
    }
}
