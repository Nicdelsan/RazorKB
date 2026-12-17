//! MCP (Model Context Protocol) server logic for RazorKB over newline-delimited JSON-RPC (stdio).
//!
//! Tools exposed to an AI agent:
//! - `search`          BM25 search over chunks and equations; every hit is cited (paper, page, section)
//! - `get`             one item in full by reference (`c12` chunk, `e5` equation, as printed by `search`)
//! - `get_source`      metadata of one document by its path
//! - `list_documents`  every document with chunk and equation counts
//!
//! `handle` is pure (one request line in, at most one response line out) so it is fully testable
//! without spawning a process.

use razorkb::{Ref, figure_to_json, hit_to_json, parse_ref};
use razorkb_core::deep::{DeepOptions, deep_search};
use razorkb_core::embed::Embedder;
use razorkb_core::rerank::Reranker;
use razorkb_core::store::{DocInfo, Entry, Hit, Scope, Store, StoreError};
use serde_json::{Value, json};

pub const MAX_LIMIT: usize = 50;

const PROTOCOL_FALLBACK: &str = "2024-11-05";

const INSTRUCTIONS: &str = "RazorKB is a local knowledge base of scientific papers and notes. Use `search` to find \
passages and equations (it understands LaTeX: `alpha_L` matches \\alpha_{\\mathrm{L}}); every hit carries a citation \
(document, page, section). Use `get` with a hit's `ref` (c12 / e5) for the full text, and `get_source` or \
`list_documents` to see what is indexed. Use `related` with a chunk ref (c12) to find similar passages across papers. `search` accepts `deep: true` \
for slower, more thorough search (embeddings + reranking) when the server has it configured. Always cite document \
and page when you use a result.";

fn ok(id: &Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn error(id: &Value, code: i64, message: &str) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}).to_string()
}

fn tool_result(text: String, is_error: bool) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": is_error})
}

fn tool_error(message: impl Into<String>) -> Value {
    tool_result(message.into(), true)
}

fn tool_json_with_note(v: Value, note: String) -> Value {
    json!({"content": [{"type": "text", "text": v.to_string()}, {"type": "text", "text": note}], "isError": false})
}

fn tool_json(v: Value) -> Value {
    tool_result(v.to_string(), false)
}

fn tools() -> Value {
    json!([
        {
            "name": "search",
            "description": "Search the knowledge base (BM25, LaTeX-aware) over text chunks and equations. Returns cited hits \
                            (document, page span, section path) ranked by relevance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Words, a symbol such as alpha_L, or LaTeX"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": 10},
                    "scope": {"type": "string", "enum": ["all", "chunks", "equations", "figures"], "default": "all"},
                    "deep": {"type": "boolean", "default": false, "description": "Slower, more thorough search over text chunks (embeddings + reranker). Only when the server has model servers configured; use for paraphrased questions."}
                },
                "required": ["query"]
            }
        },
        {
            "name": "get",
            "description": "Fetch one chunk or equation in full by its reference from a search hit (c12 = chunk, e5 = equation). \
                            Equations include the text before and after them.",
            "inputSchema": {
                "type": "object",
                "properties": {"ref": {"type": "string", "description": "Reference such as c12 or e5"}},
                "required": ["ref"]
            }
        },
        {
            "name": "get_source",
            "description": "Metadata of one indexed document by its path: title, page count, number of chunks and equations.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "doc_path as returned by search"}},
                "required": ["path"]
            }
        },
        {
            "name": "list_documents",
            "description": "List every indexed document with its title, pages, and counts of chunks and equations.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "related",
            "description": "Passages similar to a given chunk (cosine similarity of stored embeddings), across all papers. Use to follow a topic from one paper to others. Needs no model server.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "A chunk reference such as c12 (equations have no embeddings)"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": 5},
                    "model": {"type": "string", "description": "Embedding model whose vectors to use (default: the server's)"}
                },
                "required": ["ref"]
            }
        }
    ])
}

fn entry_json(e: &Entry) -> Value {
    let mut v = hit_to_json(&Hit {
        entry: e.clone(),
        score: 0.0,
    });
    if let Some(o) = v.as_object_mut() {
        o.remove("score");
    }
    v
}

fn doc_json(d: &DocInfo) -> Value {
    json!({"path": d.path, "kind": d.kind, "title": d.title, "pages": d.pages, "chunks": d.chunks, "equations": d.equations})
}

/// What a request handler can use. The model servers are optional: without them the server offers
/// keyword search, `get`, `get_source`, `list_documents` and `related` (stored vectors need no server).
pub struct Context<'a> {
    pub store: &'a Store,
    pub embedder: Option<&'a dyn Embedder>,
    pub reranker: Option<&'a dyn Reranker>,
    /// Embedding model whose stored vectors `related` uses by default.
    pub embed_model: String,
}

impl<'a> Context<'a> {
    pub fn keyword_only(store: &'a Store) -> Self {
        Self {
            store,
            embedder: None,
            reranker: None,
            embed_model: "embeddinggemma-2".into(),
        }
    }
}

fn call_tool(ctx: &Context, params: &Value) -> Value {
    let store = ctx.store;
    let name = params["name"].as_str().unwrap_or("");
    let args = &params["arguments"];
    let arg_str = |key: &str| args[key].as_str().map(str::trim).filter(|s| !s.is_empty());
    match name {
        "search" => {
            let Some(query) = arg_str("query") else {
                return tool_error("missing required argument `query` (a non-empty string)");
            };
            let limit = args["limit"]
                .as_u64()
                .map_or(10, |n| (n as usize).clamp(1, MAX_LIMIT));
            let scope = match args["scope"].as_str().unwrap_or("all") {
                "all" => Scope::All,
                "chunks" => Scope::Chunks,
                "equations" => Scope::Equations,
                "figures" => Scope::Figures,
                other => {
                    return tool_error(format!(
                        "invalid `scope` {other:?}; expected all, chunks, equations or figures"
                    ));
                }
            };
            if args["deep"].as_bool().unwrap_or(false) {
                if matches!(scope, Scope::Equations | Scope::Figures) {
                    return tool_error(
                        "deep search covers text chunks only; leave out `scope` or use \"chunks\"",
                    );
                }
                let Some(embedder) = ctx.embedder else {
                    return tool_error(
                        "deep search is not configured on this server; start razorkb-mcp with --embed-url \
                         (and optionally --rerank-url)",
                    );
                };
                return match deep_search(
                    store,
                    embedder,
                    ctx.reranker,
                    query,
                    limit,
                    &DeepOptions::default(),
                ) {
                    Ok(hits) => tool_json(Value::Array(hits.iter().map(hit_to_json).collect())),
                    Err(e) => match store.search(query, limit, Scope::Chunks) {
                        Ok(hits) => tool_json_with_note(
                            Value::Array(hits.iter().map(hit_to_json).collect()),
                            format!("deep search failed ({e}); falling back to keyword search"),
                        ),
                        Err(e2) => tool_error(format!("search failed: {e2}")),
                    },
                };
            }
            match store.search(query, limit, scope) {
                Ok(hits) => tool_json(Value::Array(hits.iter().map(hit_to_json).collect())),
                Err(e) => tool_error(format!("search failed: {e}")),
            }
        }
        "get" => {
            let Some(r) = arg_str("ref") else {
                return tool_error("missing required argument `ref` (for example c12 or e5)");
            };
            let found = match parse_ref(r) {
                Err(msg) => return tool_error(msg),
                Ok(Ref::Chunk(id)) => store.chunk(id).map(|o| o.map(|e| entry_json(&e))),
                Ok(Ref::Equation(id)) => store.equation(id).map(|o| o.map(|e| entry_json(&e))),
                Ok(Ref::Figure(id)) => store.figure(id).map(|o| o.map(|f| figure_to_json(&f))),
            };
            match found {
                Ok(Some(v)) => tool_json(v),
                Ok(None) => tool_error(format!("{r} not found")),
                Err(e) => tool_error(format!("lookup failed: {e}")),
            }
        }
        "get_source" => {
            let Some(path) = arg_str("path") else {
                return tool_error("missing required argument `path`");
            };
            match store.document(path) {
                Ok(Some(d)) => tool_json(doc_json(&d)),
                Ok(None) => tool_error(format!(
                    "document not found: {path}; use list_documents to see what is indexed"
                )),
                Err(e) => tool_error(format!("lookup failed: {e}")),
            }
        }
        "related" => {
            let Some(r) = arg_str("ref") else {
                return tool_error(
                    "missing required argument `ref` (a chunk reference such as c12)",
                );
            };
            let id = match parse_ref(r) {
                Err(msg) => return tool_error(msg),
                Ok(Ref::Equation(_) | Ref::Figure(_)) => {
                    return tool_error(
                        "only chunks have related passages; give a chunk reference such as c12",
                    );
                }
                Ok(Ref::Chunk(id)) => id,
            };
            let limit = args["limit"]
                .as_u64()
                .map_or(5, |n| (n as usize).clamp(1, MAX_LIMIT));
            let model = arg_str("model").unwrap_or(&ctx.embed_model);
            match store.related(id, model, limit) {
                Ok(hits) => tool_json(Value::Array(hits.iter().map(hit_to_json).collect())),
                Err(StoreError::NoEmbedding { .. }) => match store.chunk(id) {
                    Ok(None) => tool_error(format!("{r} not found")),
                    _ => tool_error(format!(
                        "no embedding of model {model:?} for {r}; run `razorkb embed --embed-url <server> \
                         --embed-model {model}` first"
                    )),
                },
                Err(e) => tool_error(format!("related failed: {e}")),
            }
        }
        "list_documents" => match store.documents() {
            Ok(docs) => tool_json(Value::Array(docs.iter().map(doc_json).collect())),
            Err(e) => tool_error(format!("listing failed: {e}")),
        },
        other => tool_error(format!("unknown tool: {other}")),
    }
}

/// Handle one JSON-RPC message. Returns the serialized response, or `None` for notifications.
pub fn handle_with(ctx: &Context, line: &str) -> Option<String> {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Some(error(&Value::Null, -32700, &format!("parse error: {e}"))),
    };
    let id = req.get("id")?.clone(); // no id = notification: never answered
    let method = req["method"].as_str().unwrap_or("");
    Some(match method {
        "initialize" => ok(
            &id,
            json!({
                "protocolVersion": req["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_FALLBACK),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "razorkb", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS
            }),
        ),
        "ping" => ok(&id, json!({})),
        "tools/list" => ok(&id, json!({"tools": tools()})),
        "tools/call" => ok(&id, call_tool(ctx, &req["params"])),
        _ => error(&id, -32601, &format!("method not found: {method}")),
    })
}

/// `handle_with` for a keyword-only server.
pub fn handle(store: &Store, line: &str) -> Option<String> {
    handle_with(&Context::keyword_only(store), line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use razorkb_core::chunk::{Block, BlockKind, ChunkConfig, chunk_blocks};
    use razorkb_core::scan::SourceKind;
    use razorkb_core::store::DocMeta;

    fn txt(page: u32, s: &str) -> Block {
        Block {
            kind: BlockKind::Text,
            page,
            content: s.into(),
            latex: None,
            bbox: None,
        }
    }
    fn eq(page: u32, latex: &str) -> Block {
        Block {
            kind: BlockKind::Equation,
            page,
            content: latex.into(),
            latex: Some(latex.into()),
            bbox: None,
        }
    }

    fn store() -> Store {
        let mut s = Store::open_in_memory().unwrap();
        let blocks = [
            Block {
                kind: BlockKind::Heading(1),
                page: 1,
                content: "Model".into(),
                latex: None,
                bbox: None,
            },
            txt(2, "The liquid fraction obeys the transport equation:"),
            eq(2, r"\partial_t \alpha_{\mathrm{L}} = 0"),
            txt(2, "where alpha is the volume fraction."),
            txt(3, "Bubble nucleation needs superheat."),
        ];
        let chunked = chunk_blocks(&blocks, &ChunkConfig::default());
        s.replace_document(
            &DocMeta {
                path: "papers/a.pdf".into(),
                kind: SourceKind::Pdf,
                hash: "h".into(),
                pipeline_version: 1,
                title: Some("A Study of Bubbles".into()),
                pages: 3,
            },
            &chunked,
        )
        .unwrap();
        s
    }

    fn rpc(store: &Store, req: Value) -> Value {
        serde_json::from_str(&handle(store, &req.to_string()).expect("a response")).unwrap()
    }
    fn call(store: &Store, tool: &str, args: Value) -> Value {
        rpc(
            store,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":tool,"arguments":args}}),
        )
    }
    /// The JSON payload inside a tool result's text content.
    fn payload(resp: &Value) -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    // ---- protocol ----

    #[test]
    fn initialize_negotiates_and_advertises_tools() {
        let r = rpc(
            &store(),
            json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}),
        );
        assert_eq!(r["id"], 0);
        assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
        assert!(r["result"]["capabilities"]["tools"].is_object());
        assert_eq!(r["result"]["serverInfo"]["name"], "razorkb");
        assert!(
            r["result"]["instructions"]
                .as_str()
                .unwrap()
                .contains("search")
        );
    }

    #[test]
    fn initialize_without_a_version_falls_back_to_a_known_one() {
        let r = rpc(
            &store(),
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        );
        assert!(
            r["result"]["protocolVersion"]
                .as_str()
                .unwrap()
                .starts_with("20")
        );
    }

    #[test]
    fn notifications_get_no_response() {
        let s = store();
        assert!(
            handle(
                &s,
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
            )
            .is_none()
        );
    }

    #[test]
    fn ping_and_ids_of_any_type_are_echoed() {
        let s = store();
        assert_eq!(
            rpc(&s, json!({"jsonrpc":"2.0","id":"abc","method":"ping"}))["id"],
            "abc"
        );
        assert_eq!(
            rpc(&s, json!({"jsonrpc":"2.0","id":7,"method":"ping"}))["result"],
            json!({})
        );
    }

    #[test]
    fn malformed_json_and_unknown_methods_are_jsonrpc_errors() {
        let s = store();
        let bad: Value = serde_json::from_str(&handle(&s, "{not json").unwrap()).unwrap();
        assert_eq!(bad["error"]["code"], -32700);
        assert!(bad["id"].is_null());
        let unk = rpc(&s, json!({"jsonrpc":"2.0","id":3,"method":"nope"}));
        assert_eq!(unk["error"]["code"], -32601);
        assert_eq!(unk["id"], 3);
    }

    #[test]
    fn tools_list_describes_every_tool_with_a_schema() {
        let r = rpc(
            &store(),
            json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        );
        let tools = r["result"]["tools"].as_array().unwrap();
        let names: Vec<_> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            vec!["search", "get", "get_source", "list_documents", "related"]
        );
        let search_props = &tools[0]["inputSchema"]["properties"];
        assert_eq!(search_props["deep"]["type"], "boolean");
        for t in tools {
            assert!(t["description"].as_str().unwrap().len() > 20, "{t}");
            assert_eq!(t["inputSchema"]["type"], "object");
        }
        assert_eq!(tools[0]["inputSchema"]["required"], json!(["query"]));
    }

    // ---- tools ----

    #[test]
    fn search_returns_cited_hits_as_json_text() {
        let r = call(&store(), "search", json!({"query":"nucleation superheat"}));
        assert_eq!(r["result"]["isError"], false);
        let hits = payload(&r);
        let first = &hits[0];
        assert_eq!(first["doc_path"], "papers/a.pdf");
        assert_eq!(first["doc_title"], "A Study of Bubbles");
        // the section is one chunk spanning pages 2-3; its span must contain the page with the match
        assert!(
            first["page_start"].as_u64().unwrap() <= 3 && first["page_end"].as_u64().unwrap() >= 3
        );
        assert!(first["ref"].as_str().unwrap().starts_with('c'));
        assert!(first["text"].as_str().unwrap().contains("superheat"));
    }

    #[test]
    fn search_scope_limit_and_symbol_queries() {
        let s = store();
        let eqs = payload(&call(
            &s,
            "search",
            json!({"query":"alpha_L","scope":"equations"}),
        ));
        assert_eq!(eqs.as_array().unwrap().len(), 1);
        assert_eq!(eqs[0]["kind"], "equation");
        assert!(
            eqs[0]["before"]
                .as_str()
                .unwrap()
                .contains("transport equation")
        );
        let one = payload(&call(&s, "search", json!({"query":"the","limit":1})));
        assert!(one.as_array().unwrap().len() <= 1);
        let capped = payload(&call(&s, "search", json!({"query":"the","limit":100000})));
        assert!(capped.as_array().unwrap().len() <= MAX_LIMIT);
    }

    #[test]
    fn search_argument_errors_are_tool_errors_the_agent_can_read() {
        let s = store();
        let r = call(&s, "search", json!({}));
        assert_eq!(r["result"]["isError"], true);
        assert!(
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("query")
        );
        let r = call(&s, "search", json!({"query":"x","scope":"bogus"}));
        assert_eq!(r["result"]["isError"], true);
        assert!(
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("scope")
        );
    }

    #[test]
    fn get_returns_the_full_item_by_reference() {
        let s = store();
        let hit = &payload(&call(
            &s,
            "search",
            json!({"query":"alpha_L","scope":"equations"}),
        ))[0];
        let r = call(&s, "get", json!({"ref": hit["ref"]}));
        assert_eq!(r["result"]["isError"], false);
        let item = payload(&r);
        assert_eq!(item["kind"], "equation");
        assert!(item["text"].as_str().unwrap().contains(r"\partial_t"));
        assert!(item["after"].as_str().unwrap().starts_with("where alpha"));
        assert_eq!(item["page_start"], 2);
    }

    #[test]
    fn get_unknown_or_invalid_refs_are_tool_errors() {
        let s = store();
        let r = call(&s, "get", json!({"ref":"c99999"}));
        assert_eq!(r["result"]["isError"], true);
        assert!(
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("not found")
        );
        let r = call(&s, "get", json!({"ref":"banana"}));
        assert_eq!(r["result"]["isError"], true);
        let r = call(&s, "get", json!({}));
        assert_eq!(r["result"]["isError"], true);
    }

    #[test]
    fn get_source_and_list_documents() {
        let s = store();
        let src = payload(&call(&s, "get_source", json!({"path":"papers/a.pdf"})));
        assert_eq!(src["title"], "A Study of Bubbles");
        assert_eq!(src["pages"], 3);
        assert_eq!(src["equations"], 1);
        assert!(src["chunks"].as_u64().unwrap() >= 1);
        let missing = call(&s, "get_source", json!({"path":"nope.pdf"}));
        assert_eq!(missing["result"]["isError"], true);
        let all = payload(&call(&s, "list_documents", json!({})));
        assert_eq!(all.as_array().unwrap().len(), 1);
        assert_eq!(all[0]["path"], "papers/a.pdf");
    }

    #[test]
    fn unknown_tool_is_a_tool_error() {
        let r = call(&store(), "delete_everything", json!({}));
        assert_eq!(r["result"]["isError"], true);
        assert!(
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("unknown tool")
        );
    }

    // ---- related passages and deep search ----

    use razorkb_core::embed::EmbedError;
    use razorkb_core::rerank::RerankError;
    use std::cell::RefCell;

    struct FakeEmbedder {
        fail: bool,
    }
    impl Embedder for FakeEmbedder {
        fn model_id(&self) -> &str {
            "fake"
        }
        fn embed_documents(&self, _t: &[String]) -> Result<Vec<Vec<f32>>, EmbedError> {
            unreachable!()
        }
        fn embed_query(&self, _q: &str) -> Result<Vec<f32>, EmbedError> {
            if self.fail {
                Err(EmbedError::BadResponse("down".into()))
            } else {
                Ok(vec![1.0, 0.0])
            }
        }
    }
    struct ReverseReranker {
        calls: RefCell<usize>,
    }
    impl Reranker for ReverseReranker {
        fn model_id(&self) -> &str {
            "reverse"
        }
        fn rerank(&self, _q: &str, docs: &[String]) -> Result<Vec<usize>, RerankError> {
            *self.calls.borrow_mut() += 1;
            Ok((0..docs.len()).rev().collect())
        }
    }

    /// Three single-chunk documents with hand-made 2-d vectors for model "fake".
    fn embedded_store() -> (Store, Vec<i64>) {
        let mut s = Store::open_in_memory().unwrap();
        for (path, text) in [
            ("a.pdf", "cavitation inception in nozzles"),
            ("b.pdf", "vapor pocket formation near the throat"),
            ("c.pdf", "dissolved carbon dioxide solubility"),
        ] {
            s.replace_document(
                &DocMeta {
                    path: path.into(),
                    kind: SourceKind::Pdf,
                    hash: "h".into(),
                    pipeline_version: 1,
                    title: Some(format!("Title {path}")),
                    pages: 1,
                },
                &chunk_blocks(&[txt(1, text)], &ChunkConfig::default()),
            )
            .unwrap();
        }
        let ids: Vec<i64> = s
            .chunks_missing_embeddings("fake")
            .unwrap()
            .iter()
            .map(|i| i.id)
            .collect();
        s.set_chunk_embeddings(
            "fake",
            &[
                (ids[0], vec![0.0, 1.0]),
                (ids[1], vec![1.0, 0.0]),
                (ids[2], vec![-1.0, 0.0]),
            ],
        )
        .unwrap();
        (s, ids)
    }
    fn ctx<'a>(
        store: &'a Store,
        e: Option<&'a dyn Embedder>,
        r: Option<&'a dyn Reranker>,
    ) -> Context<'a> {
        Context {
            store,
            embedder: e,
            reranker: r,
            embed_model: "fake".into(),
        }
    }
    fn call_ctx(c: &Context, tool: &str, args: Value) -> Value {
        let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":tool,"arguments":args}});
        serde_json::from_str(&handle_with(c, &req.to_string()).unwrap()).unwrap()
    }
    fn text_of(resp: &Value, i: usize) -> String {
        resp["result"]["content"][i]["text"]
            .as_str()
            .unwrap()
            .to_string()
    }

    // ---- figures ----

    fn figure_store() -> Store {
        use razorkb_core::chunk::{Block, BlockKind};
        let b = |kind, page, content: &str, bbox| Block {
            kind,
            page,
            content: content.to_string(),
            latex: None,
            bbox,
        };
        let blocks = vec![
            b(BlockKind::Heading(1), 1, "Results", None),
            b(
                BlockKind::Text,
                2,
                "The pressure drops sharply at the inlet, see Fig. 2a.",
                None,
            ),
            b(BlockKind::Chart, 2, "", Some([10.0, 20.0, 110.0, 80.0])),
            b(
                BlockKind::Caption,
                2,
                "Fig. 2. Pressure along the wall.",
                None,
            ),
        ];
        let mut s = Store::open_in_memory().unwrap();
        s.replace_document_with_figures(
            &DocMeta {
                path: "papers/f.pdf".into(),
                kind: SourceKind::Pdf,
                hash: "h".into(),
                pipeline_version: 1,
                title: Some("Wall Pressure".into()),
                pages: 3,
            },
            &chunk_blocks(&blocks, &ChunkConfig::default()),
            &razorkb_core::figures::extract_figures(&blocks),
        )
        .unwrap();
        s
    }

    #[test]
    fn search_scope_figures_finds_a_figure_by_caption_or_discussion() {
        let s = figure_store();
        for q in ["pressure along the wall", "drops sharply"] {
            let hits = payload(&call(&s, "search", json!({"query": q, "scope": "figures"})));
            assert_eq!(hits.as_array().unwrap().len(), 1, "{q}");
            assert_eq!(hits[0]["kind"], "figure");
            assert_eq!(hits[0]["label"], "Fig. 2");
            assert!(hits[0]["ref"].as_str().unwrap().starts_with('f'));
        }
        let all = payload(&call(&s, "search", json!({"query": "pressure"})));
        assert!(
            all.as_array()
                .unwrap()
                .iter()
                .all(|h| h["kind"] != "figure")
        );
    }

    #[test]
    fn get_a_figure_returns_caption_geometry_and_citing_passages() {
        let s = figure_store();
        let hit = payload(&call(
            &s,
            "search",
            json!({"query": "pressure", "scope": "figures"}),
        ));
        let r = hit[0]["ref"].as_str().unwrap().to_string();
        let f = payload(&call(&s, "get", json!({"ref": r})));
        assert_eq!(f["label"], "Fig. 2");
        assert_eq!(f["figure_kind"], "chart");
        assert_eq!(f["page"], 2);
        assert_eq!(f["bbox"], json!([10.0, 20.0, 110.0, 80.0]));
        assert_eq!(f["citing"][0]["panels"], json!(["a"]));
        assert!(
            f["citing"][0]["excerpt"]
                .as_str()
                .unwrap()
                .contains("drops sharply")
        );
        let missing = call(&s, "get", json!({"ref": "f999"}));
        assert_eq!(missing["result"]["isError"], true);
    }

    #[test]
    fn related_and_deep_refuse_figures_with_a_clear_message() {
        let s = figure_store();
        let c = ctx(&s, None, None);
        let r = call_ctx(&c, "related", json!({"ref": "f1"}));
        assert_eq!(r["result"]["isError"], true);
        assert!(text_of(&r, 0).contains("chunk"), "{}", text_of(&r, 0));
        let d = call_ctx(
            &c,
            "search",
            json!({"query": "x", "deep": true, "scope": "figures"}),
        );
        assert_eq!(d["result"]["isError"], true);
    }

    #[test]
    fn related_returns_similar_chunks_with_citations_excluding_the_chunk_itself() {
        let (s, ids) = embedded_store();
        let c = ctx(&s, None, None);
        let r = call_ctx(&c, "related", json!({"ref": format!("c{}", ids[1])}));
        assert_eq!(r["result"]["isError"], false, "{r}");
        let hits: Value = serde_json::from_str(&text_of(&r, 0)).unwrap();
        let refs: Vec<_> = hits
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["ref"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(refs, vec![format!("c{}", ids[0]), format!("c{}", ids[2])]);
        assert_eq!(hits[0]["doc_path"], "a.pdf");
        assert!(hits[0]["score"].as_f64().unwrap() > hits[1]["score"].as_f64().unwrap());
        let limited = call_ctx(
            &c,
            "related",
            json!({"ref": format!("c{}", ids[1]), "limit": 1}),
        );
        assert_eq!(
            serde_json::from_str::<Value>(&text_of(&limited, 0))
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn related_errors_tell_the_agent_what_to_do() {
        let (s, ids) = embedded_store();
        let c = ctx(&s, None, None);
        let on_eq = call_ctx(&c, "related", json!({"ref": "e1"}));
        assert_eq!(on_eq["result"]["isError"], true);
        assert!(text_of(&on_eq, 0).contains("chunk"));
        let missing = call_ctx(&c, "related", json!({"ref": "c99999"}));
        assert!(text_of(&missing, 0).contains("not found"));
        let no_args = call_ctx(&c, "related", json!({}));
        assert_eq!(no_args["result"]["isError"], true);
        let other_model = call_ctx(
            &c,
            "related",
            json!({"ref": format!("c{}", ids[0]), "model": "never-embedded"}),
        );
        assert_eq!(other_model["result"]["isError"], true);
        assert!(text_of(&other_model, 0).contains("razorkb embed"));
    }

    #[test]
    fn deep_search_needs_a_configured_embedder() {
        let (s, _) = embedded_store();
        let r = call_ctx(
            &ctx(&s, None, None),
            "search",
            json!({"query": "cavitation", "deep": true}),
        );
        assert_eq!(r["result"]["isError"], true);
        assert!(text_of(&r, 0).contains("not configured"));
    }

    #[test]
    fn deep_search_returns_chunks_and_uses_the_reranker_when_present() {
        let (s, ids) = embedded_store();
        let e = FakeEmbedder { fail: false };
        let rr = ReverseReranker {
            calls: RefCell::new(0),
        };
        let plain = call_ctx(
            &ctx(&s, Some(&e), None),
            "search",
            json!({"query": "cavitation", "deep": true, "limit": 3}),
        );
        assert_eq!(plain["result"]["isError"], false, "{plain}");
        let hybrid: Value = serde_json::from_str(&text_of(&plain, 0)).unwrap();
        assert_eq!(
            hybrid[0]["ref"],
            format!("c{}", ids[0]),
            "keyword match first in the hybrid ranking"
        );
        assert!(
            hybrid
                .as_array()
                .unwrap()
                .iter()
                .all(|h| h["kind"] == "chunk")
        );
        let deep = call_ctx(
            &ctx(&s, Some(&e), Some(&rr)),
            "search",
            json!({"query": "cavitation", "deep": true, "limit": 3}),
        );
        let reranked: Value = serde_json::from_str(&text_of(&deep, 0)).unwrap();
        assert_eq!(
            reranked[0]["ref"], hybrid[2]["ref"],
            "the reranker (which reverses) decides the order"
        );
        assert_eq!(*rr.calls.borrow(), 1);
        assert_eq!(
            deep["result"]["content"].as_array().unwrap().len(),
            1,
            "no note when everything worked"
        );
    }

    #[test]
    fn a_failing_embedding_server_falls_back_to_keyword_results_with_a_note() {
        let (s, ids) = embedded_store();
        let e = FakeEmbedder { fail: true };
        let r = call_ctx(
            &ctx(&s, Some(&e), None),
            "search",
            json!({"query": "cavitation", "deep": true}),
        );
        assert_eq!(r["result"]["isError"], false);
        let hits: Value = serde_json::from_str(&text_of(&r, 0)).unwrap();
        assert_eq!(hits[0]["ref"], format!("c{}", ids[0]));
        assert!(
            text_of(&r, 1).contains("falling back to keyword search"),
            "{r}"
        );
    }

    #[test]
    fn deep_search_is_for_chunks_only() {
        let (s, _) = embedded_store();
        let e = FakeEmbedder { fail: false };
        let r = call_ctx(
            &ctx(&s, Some(&e), None),
            "search",
            json!({"query": "x", "deep": true, "scope": "equations"}),
        );
        assert_eq!(r["result"]["isError"], true);
        assert!(text_of(&r, 0).contains("chunks"));
    }

    #[test]
    fn instructions_mention_related_and_deep_search() {
        let r = rpc(
            &store(),
            json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}),
        );
        let text = r["result"]["instructions"].as_str().unwrap();
        assert!(text.contains("related") && text.contains("deep"), "{text}");
    }
}
