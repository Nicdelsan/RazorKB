//! In-process stand-in for llama-server's `/v1/embeddings` and `/v1/rerank` (test support).
//!
//! Embeddings are hashed bag-of-words vectors, so texts sharing words are similar (deterministic, no model).
//! Rerank scores are the number of query words found in each document. Runs on a random loopback port.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub dim: usize,
    /// Reject (HTTP 400) any embedding input longer than this many characters, like a small context window.
    pub max_input_chars: Option<usize>,
    /// Answer rerank requests with an out-of-range document index.
    pub rerank_bad_index: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            max_input_chars: None,
            rerank_bad_index: false,
        }
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2)
        .map(String::from)
        .collect()
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic unit-length hashed bag-of-words embedding.
pub fn hash_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    for w in words(text) {
        v[(fnv1a(&w) % dim as u64) as usize] += 1.0;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

pub struct MockLlama {
    addr: String,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    inputs: Arc<Mutex<Vec<String>>>,
    embed_requests: Arc<AtomicUsize>,
    rerank_requests: Arc<AtomicUsize>,
}

struct Shared {
    cfg: MockConfig,
    inputs: Arc<Mutex<Vec<String>>>,
    embed_requests: Arc<AtomicUsize>,
    rerank_requests: Arc<AtomicUsize>,
}

impl MockLlama {
    pub fn start(cfg: MockConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let inputs = Arc::new(Mutex::new(Vec::new()));
        let embed_requests = Arc::new(AtomicUsize::new(0));
        let rerank_requests = Arc::new(AtomicUsize::new(0));
        let shared = Shared {
            cfg,
            inputs: inputs.clone(),
            embed_requests: embed_requests.clone(),
            rerank_requests: rerank_requests.clone(),
        };
        let stop2 = stop.clone();
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    let _ = handle(stream, &shared);
                }
            }
        });
        Self {
            addr,
            stop,
            handle: Some(handle),
            inputs,
            embed_requests,
            rerank_requests,
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Every embedding input received so far, in order.
    pub fn received_inputs(&self) -> Vec<String> {
        self.inputs.lock().unwrap().clone()
    }

    pub fn embed_requests(&self) -> usize {
        self.embed_requests.load(Ordering::SeqCst)
    }

    pub fn rerank_requests(&self) -> usize {
        self.rerank_requests.load(Ordering::SeqCst)
    }
}

impl Drop for MockLlama {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(&self.addr); // wake the accept loop
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

fn handle(mut stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line.trim().is_empty() {
            break;
        }
        if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
    let path = request_line.split_whitespace().nth(1).unwrap_or("");

    match path {
        "/health" => respond(&mut stream, "200 OK", r#"{"status":"ok"}"#),
        "/v1/embeddings" => {
            shared.embed_requests.fetch_add(1, Ordering::SeqCst);
            let inputs: Vec<String> = match &json["input"] {
                serde_json::Value::String(s) => vec![s.clone()],
                serde_json::Value::Array(a) => a
                    .iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect(),
                _ => Vec::new(),
            };
            shared.inputs.lock().unwrap().extend(inputs.iter().cloned());
            if let Some(max) = shared.cfg.max_input_chars
                && inputs.iter().any(|i| i.chars().count() > max)
            {
                return respond(
                    &mut stream,
                    "400 Bad Request",
                    r#"{"error":{"code":400,"message":"input is larger than the max context size"}}"#,
                );
            }
            let data: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(i, t)| serde_json::json!({"index": i, "object": "embedding", "embedding": hash_embedding(t, shared.cfg.dim)}))
                .collect();
            respond(
                &mut stream,
                "200 OK",
                &serde_json::json!({"object": "list", "data": data}).to_string(),
            )
        }
        "/v1/rerank" => {
            shared.rerank_requests.fetch_add(1, Ordering::SeqCst);
            let query = words(json["query"].as_str().unwrap_or(""));
            let docs: Vec<String> = json["documents"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let mut results: Vec<_> = docs
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let dw = words(d);
                    let score = query.iter().filter(|q| dw.contains(q)).count() as f64;
                    serde_json::json!({"index": i, "relevance_score": score})
                })
                .collect();
            if shared.cfg.rerank_bad_index {
                results.push(serde_json::json!({"index": docs.len() + 5, "relevance_score": 99.0}));
            }
            respond(
                &mut stream,
                "200 OK",
                &serde_json::json!({"results": results}).to_string(),
            )
        }
        _ => respond(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
    }
}
