//! Spawns the real `razorkb-mcp` binary and talks JSON-RPC to it over stdio.

use razorkb_core::chunk::{Block, BlockKind, ChunkConfig, chunk_blocks};
use razorkb_core::embed::HttpEmbedder;
use razorkb_core::ingest::embed_missing;
use razorkb_core::mock::{MockConfig, MockLlama};
use razorkb_core::scan::SourceKind;
use razorkb_core::store::{DocMeta, Store};
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};
use tempfile::tempdir;

fn make_db(path: &std::path::Path) {
    let mut s = Store::open(path).unwrap();
    let blocks = [Block {
        kind: BlockKind::Text,
        page: 4,
        content: "Gas release shows diffusive hysteresis during pressure recovery.".into(),
        latex: None,
        bbox: None,
    }];
    s.replace_document(
        &DocMeta {
            path: "paper.pdf".into(),
            kind: SourceKind::Pdf,
            hash: "h".into(),
            pipeline_version: 1,
            title: Some("Gas Release".into()),
            pages: 9,
        },
        &chunk_blocks(&blocks, &ChunkConfig::default()),
    )
    .unwrap();
}

fn run(db: &std::path::Path, input: &str) -> (Vec<Value>, std::process::ExitStatus, String) {
    run_args(db, &[], input)
}

fn run_args(
    db: &std::path::Path,
    extra: &[&str],
    input: &str,
) -> (Vec<Value>, std::process::ExitStatus, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_razorkb-mcp"))
        .args(["--db", db.to_str().unwrap()])
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap(); // dropped = EOF
    let out = child.wait_with_output().unwrap();
    let lines = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            serde_json::from_str(l).unwrap_or_else(|e| panic!("non-JSON line on stdout {l:?}: {e}"))
        })
        .collect();
    (
        lines,
        out.status,
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

#[test]
fn a_full_client_session_gets_one_response_per_request() {
    let d = tempdir().unwrap();
    let db = d.path().join("kb.sqlite");
    make_db(&db);
    let session = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search","arguments":{"query":"hysteresis"}}}),
    ]
    .map(|v| v.to_string())
    .join("\n")
        + "\n\n"; // trailing blank line must be ignored

    let (responses, status, err) = run(&db, &session);
    assert!(status.success(), "{err}");
    assert_eq!(
        responses.len(),
        3,
        "the notification and the blank line get no reply: {responses:?}"
    );
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "razorkb");
    assert_eq!(responses[1]["result"]["tools"].as_array().unwrap().len(), 5);
    let text = responses[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let hits: Value = serde_json::from_str(text).unwrap();
    assert_eq!(hits[0]["doc_path"], "paper.pdf");
    assert_eq!(hits[0]["page_start"], 4);
}

#[test]
fn a_bad_line_gets_a_parse_error_and_the_server_keeps_running() {
    let d = tempdir().unwrap();
    let db = d.path().join("kb.sqlite");
    make_db(&db);
    let (responses, status, _) = run(
        &db,
        "garbage\n{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n",
    );
    assert!(status.success());
    assert_eq!(responses[0]["error"]["code"], -32700);
    assert_eq!(responses[1]["id"], 9);
}

#[test]
fn a_missing_database_fails_fast_with_a_clear_stderr_and_a_clean_stdout() {
    let d = tempdir().unwrap();
    let (responses, status, err) = run(&d.path().join("nope.sqlite"), "");
    assert!(!status.success());
    assert!(responses.is_empty(), "stdout is reserved for the protocol");
    assert!(err.contains("ingest"), "{err}");
}

/// Three single-chunk documents, embedded with model "m1" through the mock server.
fn make_embedded_db(path: &std::path::Path, mock: &MockLlama) {
    let mut s = Store::open(path).unwrap();
    for (name, text) in [
        (
            "a.pdf",
            "Gas release shows diffusive hysteresis during pressure recovery.",
        ),
        (
            "b.pdf",
            "Hysteresis loops appear in gas release curves after pressure cycles.",
        ),
        ("c.pdf", "Turbulence closure models for swirling flows."),
    ] {
        let blocks = [Block {
            kind: BlockKind::Text,
            page: 2,
            content: text.into(),
            latex: None,
            bbox: None,
        }];
        s.replace_document(
            &DocMeta {
                path: name.into(),
                kind: SourceKind::Pdf,
                hash: "h".into(),
                pipeline_version: 1,
                title: Some(name.into()),
                pages: 4,
            },
            &chunk_blocks(&blocks, &ChunkConfig::default()),
        )
        .unwrap();
    }
    embed_missing(
        &mut s,
        &HttpEmbedder::new(&mock.base_url(), "m1"),
        &mut |_, _| {},
    )
    .unwrap();
}

fn tool_payload(resp: &Value) -> Value {
    serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[test]
fn related_and_deep_search_work_over_stdio_with_model_servers() {
    let d = tempdir().unwrap();
    let db = d.path().join("kb.sqlite");
    let mock = MockLlama::start(MockConfig::default());
    make_embedded_db(&db, &mock);
    let url = mock.base_url();
    let session = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search","arguments":{"query":"hysteresis in gas release","deep":true,"limit":3}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"related","arguments":{"ref":"c1","limit":2}}}),
    ]
    .map(|v| v.to_string())
    .join("\n")
        + "\n";
    let (responses, status, err) = run_args(
        &db,
        &[
            "--embed-url",
            &url,
            "--embed-model",
            "m1",
            "--rerank-url",
            &url,
            "--rerank-model",
            "mock-rerank",
        ],
        &session,
    );
    assert!(status.success(), "{err}");
    let deep = tool_payload(&responses[0]);
    assert_eq!(
        responses[0]["result"]["isError"], false,
        "{:?}",
        responses[0]
    );
    let top_docs: Vec<_> = deep
        .as_array()
        .unwrap()
        .iter()
        .take(2)
        .map(|h| h["doc_path"].as_str().unwrap())
        .collect();
    assert!(
        top_docs.contains(&"a.pdf") && top_docs.contains(&"b.pdf"),
        "the two hysteresis papers lead: {top_docs:?}"
    );
    assert_eq!(mock.rerank_requests(), 1, "the reranker was consulted once");
    let related = tool_payload(&responses[1]);
    assert_eq!(
        related[0]["doc_path"], "b.pdf",
        "the other hysteresis paper is c1's nearest neighbour"
    );
}

#[test]
fn without_model_servers_deep_is_refused_but_related_still_works() {
    let d = tempdir().unwrap();
    let db = d.path().join("kb.sqlite");
    {
        let mock = MockLlama::start(MockConfig::default());
        make_embedded_db(&db, &mock);
    } // model server gone
    let session = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search","arguments":{"query":"hysteresis","deep":true}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"related","arguments":{"ref":"c1"}}}),
    ]
    .map(|v| v.to_string())
    .join("\n")
        + "\n";
    let (responses, status, err) = run_args(&db, &["--embed-model", "m1"], &session);
    assert!(status.success(), "{err}");
    assert_eq!(responses[0]["result"]["isError"], true);
    assert!(
        responses[0]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("not configured")
    );
    assert_eq!(responses[1]["result"]["isError"], false);
    assert!(!tool_payload(&responses[1]).as_array().unwrap().is_empty());
}
