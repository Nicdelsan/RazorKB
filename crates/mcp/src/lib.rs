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

use razorkb::{Ref, hit_to_json, parse_ref};
use razorkb_core::store::{DocInfo, Entry, Hit, Scope, Store};
use serde_json::{Value, json};

pub const MAX_LIMIT: usize = 50;

const PROTOCOL_FALLBACK: &str = "2024-11-05";

const INSTRUCTIONS: &str = "RazorKB is a local knowledge base of scientific papers and notes. Use `search` to find \
passages and equations (it understands LaTeX: `alpha_L` matches \\alpha_{\\mathrm{L}}); every hit carries a citation \
(document, page, section). Use `get` with a hit's `ref` (c12 / e5) for the full text, and `get_source` or \
`list_documents` to see what is indexed. Always cite document and page when you use a result.";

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
                    "scope": {"type": "string", "enum": ["all", "chunks", "equations"], "default": "all"}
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

fn call_tool(store: &Store, params: &Value) -> Value {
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
                other => {
                    return tool_error(format!(
                        "invalid `scope` {other:?}; expected all, chunks or equations"
                    ));
                }
            };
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
                Ok(Ref::Chunk(id)) => store.chunk(id),
                Ok(Ref::Equation(id)) => store.equation(id),
            };
            match found {
                Ok(Some(e)) => tool_json(entry_json(&e)),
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
        "list_documents" => match store.documents() {
            Ok(docs) => tool_json(Value::Array(docs.iter().map(doc_json).collect())),
            Err(e) => tool_error(format!("listing failed: {e}")),
        },
        other => tool_error(format!("unknown tool: {other}")),
    }
}

/// Handle one JSON-RPC message. Returns the serialized response, or `None` for notifications.
pub fn handle(store: &Store, line: &str) -> Option<String> {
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
        "tools/call" => ok(&id, call_tool(store, &req["params"])),
        _ => error(&id, -32601, &format!("method not found: {method}")),
    })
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
        assert_eq!(names, vec!["search", "get", "get_source", "list_documents"]);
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
}
