//! Presentation helpers for the `razorkb` CLI: reference parsing and result formatting.

use razorkb_core::figures::FigureKind;
use razorkb_core::store::{Citation, Entry, FigureRecord, Hit, HitKind};

/// Local model servers (OpenAI-compatible; see scripts/serve-embed.sh and scripts/serve-rerank.sh).
/// Shared by `razorkb` and `razorkb-mcp`.
#[derive(clap::Args, Clone, Debug)]
pub struct ModelArgs {
    /// Embedding server, e.g. http://127.0.0.1:18521
    #[arg(long, env = "RAZORKB_EMBED_URL")]
    pub embed_url: Option<String>,
    /// Embedding model name; known names (embeddinggemma-2, nomic-v1.5, qwen3-embedding-*) get their prompts
    #[arg(long, env = "RAZORKB_EMBED_MODEL", default_value = "embeddinggemma-2")]
    pub embed_model: String,
    /// Override the model's query prefix
    #[arg(long)]
    pub embed_query_prefix: Option<String>,
    /// Override the model's document prefix
    #[arg(long)]
    pub embed_doc_prefix: Option<String>,
    /// Reranking server, e.g. http://127.0.0.1:18522
    #[arg(long, env = "RAZORKB_RERANK_URL")]
    pub rerank_url: Option<String>,
    #[arg(
        long,
        env = "RAZORKB_RERANK_MODEL",
        default_value = "qwen3-reranker-0.6b"
    )]
    pub rerank_model: String,
}

impl Default for ModelArgs {
    fn default() -> Self {
        Self {
            embed_url: None,
            embed_model: "embeddinggemma-2".into(),
            embed_query_prefix: None,
            embed_doc_prefix: None,
            rerank_url: None,
            rerank_model: "qwen3-reranker-0.6b".into(),
        }
    }
}

impl ModelArgs {
    /// The embedder, if `--embed-url` was given: the model's preset prompts, then individual overrides.
    pub fn embedder(&self) -> Option<razorkb_core::embed::HttpEmbedder> {
        let mut e = razorkb_core::embed::HttpEmbedder::preset(
            self.embed_url.as_deref()?,
            &self.embed_model,
        );
        if let Some(q) = &self.embed_query_prefix {
            e = e.with_query_prefix(q);
        }
        if let Some(d) = &self.embed_doc_prefix {
            e = e.with_doc_prefix(d);
        }
        Some(e)
    }

    pub fn reranker(&self) -> Option<razorkb_core::rerank::HttpReranker> {
        self.rerank_url
            .as_deref()
            .map(|u| razorkb_core::rerank::HttpReranker::new(u, &self.rerank_model))
    }
}

/// A stable handle for a stored item, as printed in search results: `c12` (chunk) or `e5` (equation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ref {
    Chunk(i64),
    Equation(i64),
    Figure(i64),
}

/// Parse `c12`, `e5`, `f3`, `chunk:12`, `eq:5` or `fig:3` (case-insensitive).
pub fn parse_ref(s: &str) -> Result<Ref, String> {
    let t = s.trim().to_lowercase();
    let parsed = ["chunk:", "eq:", "fig:", "figure:", "c", "e", "f"]
        .iter()
        .find_map(|p| t.strip_prefix(p).map(|rest| (*p, rest)))
        .and_then(|(p, digits)| {
            let id = (!digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
                .then(|| digits.parse::<i64>().ok())
                .flatten()?;
            Some(match p {
                "chunk:" | "c" => Ref::Chunk(id),
                "eq:" | "e" => Ref::Equation(id),
                _ => Ref::Figure(id),
            })
        });
    parsed.ok_or_else(|| {
        format!("not a valid reference {s:?}; expected something like c12 (chunk), e5 (equation) or f3 (figure)")
    })
}

/// One-line version of `text`: whitespace collapsed, cut at `max_chars` characters with an ellipsis.
pub fn snippet(text: &str, max_chars: usize) -> String {
    let one = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() > max_chars {
        let cut: String = one.chars().take(max_chars).collect();
        format!("{cut}…")
    } else {
        one
    }
}

/// `Title (path) · p.3 · Method > Setup`; pages shown as `pp.3–4` for a span; title falls back to path.
pub fn citation_line(c: &Citation) -> String {
    let head = match &c.doc_title {
        Some(t) => format!("{t} ({})", c.doc_path),
        None => c.doc_path.clone(),
    };
    let pages = if c.page_start == c.page_end {
        format!("p.{}", c.page_start)
    } else {
        format!("pp.{}–{}", c.page_start, c.page_end)
    };
    let mut parts = vec![head, pages];
    if !c.section_path.is_empty() {
        parts.push(c.section_path.join(" > "));
    }
    parts.join(" · ")
}

pub fn hit_to_json(h: &Hit) -> serde_json::Value {
    let e = &h.entry;
    let mut v = serde_json::json!({
        "ref": ref_of(e),
        "kind": match e.kind { HitKind::Chunk => "chunk", HitKind::Equation => "equation", HitKind::Figure => "figure" },
        "score": h.score,
        "doc_path": e.citation.doc_path,
        "doc_title": e.citation.doc_title,
        "page_start": e.citation.page_start,
        "page_end": e.citation.page_end,
        "section_path": e.citation.section_path,
        "text": e.text,
        "before": e.before,
        "after": e.after,
    });
    if e.kind == HitKind::Figure {
        v["label"] = serde_json::json!(e.before); // a figure's `before` is its label ("Fig. 2")
    }
    v
}

/// A figure with its citing paragraphs, for `show` and the MCP `get` tool.
pub fn figure_to_json(f: &FigureRecord) -> serde_json::Value {
    serde_json::json!({
        "ref": format!("f{}", f.id),
        "kind": "figure",
        "label": f.label,
        "number": f.number,
        "caption": f.caption,
        "figure_kind": figure_kind_name(f.kind),
        "doc_path": f.citation.doc_path,
        "doc_title": f.citation.doc_title,
        "page": f.citation.page_start,
        "section_path": f.citation.section_path,
        "bbox": f.bbox,
        "panels": f.panels.len(),
        "citing": f.citing.iter().map(|c| serde_json::json!({
            "ref": format!("c{}", c.chunk_id),
            "panels": c.panels,
            "excerpt": c.excerpt,
        })).collect::<Vec<_>>(),
    })
}

pub fn figure_kind_name(k: FigureKind) -> &'static str {
    match k {
        FigureKind::Image => "image",
        FigureKind::Chart => "chart",
        FigureKind::Mixed => "mixed",
    }
}

/// Full text of a figure: caption, geometry, and the passages that discuss it.
pub fn render_figure(f: &FigureRecord) -> String {
    let label = if f.label.is_empty() {
        "(uncaptioned figure)"
    } else {
        f.label.as_str()
    };
    let mut out = format!(
        "[f{}]  {}\n{label} ({}, {} panel{}{})\n",
        f.id,
        citation_line(&f.citation),
        figure_kind_name(f.kind),
        f.panels.len(),
        if f.panels.len() == 1 { "" } else { "s" },
        f.bbox
            .map(|b| format!(", box [{:.0}, {:.0}, {:.0}, {:.0}]", b[0], b[1], b[2], b[3]))
            .unwrap_or_default(),
    );
    if !f.caption.is_empty() {
        out.push_str(&format!("\n{}\n", f.caption));
    }
    if f.citing.is_empty() {
        out.push_str("\nNo passage cites this figure.\n");
    } else {
        out.push_str(&format!(
            "\nDiscussed in {} passage{}:\n",
            f.citing.len(),
            if f.citing.len() == 1 { "" } else { "s" }
        ));
        for c in &f.citing {
            let panels = if c.panels.is_empty() {
                String::new()
            } else {
                format!(" (panels {})", c.panels.join(", "))
            };
            out.push_str(&format!(
                "  [c{}]{panels} {}\n",
                c.chunk_id,
                snippet(&c.excerpt, 400)
            ));
        }
    }
    out
}

/// Numbered human-readable result list.
pub fn render_hits(hits: &[Hit]) -> String {
    if hits.is_empty() {
        return "no results\n".to_string();
    }
    let mut out = String::new();
    for (i, h) in hits.iter().enumerate() {
        let e = &h.entry;
        out.push_str(&format!(
            "{}. [{}] {:.3}  {}\n",
            i + 1,
            ref_of(e),
            h.score,
            citation_line(&e.citation)
        ));
        match e.kind {
            HitKind::Chunk => out.push_str(&format!("   {}\n", snippet(&e.text, 240))),
            HitKind::Equation => {
                out.push_str(&format!("   {}\n", snippet(&e.text, 200)));
                if !e.before.trim().is_empty() {
                    out.push_str(&format!("   ← {}\n", snippet(&e.before, 120)));
                }
                if !e.after.trim().is_empty() {
                    out.push_str(&format!("   → {}\n", snippet(&e.after, 120)));
                }
            }
            HitKind::Figure => {
                out.push_str(&format!("   {}: {}\n", e.before, snippet(&e.text, 200)));
                if !e.after.trim().is_empty() {
                    out.push_str(&format!("   ← {}\n", snippet(&e.after, 240)));
                }
            }
        }
        out.push('\n');
    }
    out
}

/// Full text of one entry with its citation (used by `show`).
pub fn render_entry(e: &Entry) -> String {
    let mut out = format!(
        "[{}]  {}\n\n{}\n",
        ref_of(e),
        citation_line(&e.citation),
        e.text
    );
    if e.kind == HitKind::Equation {
        if !e.before.trim().is_empty() {
            out.push_str(&format!("\nbefore: {}\n", e.before));
        }
        if !e.after.trim().is_empty() {
            out.push_str(&format!("after:  {}\n", e.after));
        }
    }
    out
}

pub fn ref_of(e: &Entry) -> String {
    match e.kind {
        HitKind::Chunk => format!("c{}", e.id),
        HitKind::Equation => format!("e{}", e.id),
        HitKind::Figure => format!("f{}", e.id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cit(title: Option<&str>, p0: u32, p1: u32, sec: &[&str]) -> Citation {
        Citation {
            doc_path: "papers/a.pdf".into(),
            doc_title: title.map(String::from),
            page_start: p0,
            page_end: p1,
            section_path: sec.iter().map(|s| s.to_string()).collect(),
        }
    }
    fn chunk_hit() -> Hit {
        Hit {
            entry: Entry {
                kind: HitKind::Chunk,
                id: 12,
                citation: cit(Some("A Study"), 3, 3, &["Method", "Setup"]),
                text: "Bubbles grow\nby heat   diffusion.".into(),
                before: String::new(),
                after: String::new(),
            },
            score: 1.5,
        }
    }
    fn eq_hit() -> Hit {
        Hit {
            entry: Entry {
                kind: HitKind::Equation,
                id: 5,
                citation: cit(Some("A Study"), 2, 2, &["Model"]),
                text: r"u = \frac{dR}{dt}".into(),
                before: "The velocity is".into(),
                after: "where u is velocity.".into(),
            },
            score: 0.9,
        }
    }

    #[test]
    fn model_args_without_urls_configure_nothing() {
        let m = ModelArgs::default();
        assert!(m.embedder().is_none() && m.reranker().is_none());
    }

    #[test]
    fn model_args_build_clients_with_preset_prompts_and_individual_overrides() {
        use razorkb_core::embed::Embedder;
        use razorkb_core::mock::{MockConfig, MockLlama};
        let mock = MockLlama::start(MockConfig::default());
        let m = ModelArgs {
            embed_url: Some(mock.base_url()),
            embed_model: "nomic-v1.5".into(),
            ..Default::default()
        };
        let e = m.embedder().unwrap();
        assert_eq!(e.model_id(), "nomic-v1.5");
        e.embed_documents(&["d".to_string()]).unwrap();
        e.embed_query("q").unwrap();
        let only_query = ModelArgs {
            embed_query_prefix: Some("Q: ".into()),
            ..m.clone()
        };
        let e2 = only_query.embedder().unwrap();
        e2.embed_documents(&["d".to_string()]).unwrap();
        e2.embed_query("q").unwrap();
        assert_eq!(
            mock.received_inputs(),
            vec![
                "search_document: d",
                "search_query: q",
                "search_document: d",
                "Q: q"
            ],
            "an override replaces only the prefix it names"
        );
        let r = ModelArgs {
            rerank_url: Some(mock.base_url()),
            ..Default::default()
        }
        .reranker()
        .unwrap();
        assert_eq!(
            razorkb_core::rerank::Reranker::model_id(&r),
            "qwen3-reranker-0.6b"
        );
    }

    #[test]
    fn parse_ref_accepts_the_printed_forms() {
        assert_eq!(parse_ref("c12"), Ok(Ref::Chunk(12)));
        assert_eq!(parse_ref("e5"), Ok(Ref::Equation(5)));
        assert_eq!(parse_ref("E5"), Ok(Ref::Equation(5)));
        assert_eq!(parse_ref("chunk:12"), Ok(Ref::Chunk(12)));
        assert_eq!(parse_ref("eq:5"), Ok(Ref::Equation(5)));
        assert_eq!(parse_ref(" c7 "), Ok(Ref::Chunk(7)));
    }

    #[test]
    fn parse_ref_rejects_nonsense_with_a_helpful_message() {
        for bad in ["", "12", "c", "cx", "e-1", "x5", "c1.5"] {
            let err = parse_ref(bad).unwrap_err();
            assert!(err.contains("c12") || err.contains("e5"), "{bad:?}: {err}");
        }
    }

    #[test]
    fn snippet_collapses_whitespace_and_truncates_on_char_boundaries() {
        assert_eq!(snippet("a\n\n  b \t c", 50), "a b c");
        assert_eq!(snippet("short", 50), "short");
        assert_eq!(snippet("abcdefghij", 5), "abcde…");
        assert_eq!(snippet("αβγδεζηθ", 3), "αβγ…");
        assert_eq!(snippet("", 5), "");
    }

    #[test]
    fn citation_line_variants() {
        assert_eq!(
            citation_line(&cit(Some("A Study"), 3, 3, &["Method", "Setup"])),
            "A Study (papers/a.pdf) · p.3 · Method > Setup"
        );
        assert_eq!(
            citation_line(&cit(Some("A Study"), 3, 4, &[])),
            "A Study (papers/a.pdf) · pp.3–4"
        );
        assert_eq!(citation_line(&cit(None, 1, 1, &[])), "papers/a.pdf · p.1");
    }

    #[test]
    fn json_has_everything_an_agent_needs() {
        let v = hit_to_json(&eq_hit());
        assert_eq!(v["ref"], "e5");
        assert_eq!(v["kind"], "equation");
        assert_eq!(v["score"], 0.9);
        assert_eq!(v["doc_path"], "papers/a.pdf");
        assert_eq!(v["doc_title"], "A Study");
        assert_eq!(v["page_start"], 2);
        assert_eq!(v["section_path"], serde_json::json!(["Model"]));
        assert_eq!(v["text"], r"u = \frac{dR}{dt}");
        assert_eq!(v["before"], "The velocity is");
        let c = hit_to_json(&chunk_hit());
        assert_eq!(c["ref"], "c12");
        assert_eq!(c["kind"], "chunk");
        assert!(c["doc_title"].is_string());
        let mut h = chunk_hit();
        h.entry.citation.doc_title = None;
        assert!(hit_to_json(&h)["doc_title"].is_null());
    }

    #[test]
    fn render_hits_is_numbered_cited_and_single_line_per_snippet() {
        let out = render_hits(&[chunk_hit(), eq_hit()]);
        assert!(out.contains("1. [c12]"), "{out}");
        assert!(out.contains("2. [e5]"), "{out}");
        assert!(
            out.contains("A Study (papers/a.pdf) · p.3 · Method > Setup"),
            "{out}"
        );
        assert!(
            out.contains("Bubbles grow by heat diffusion."),
            "newlines collapsed: {out}"
        );
        assert!(
            out.contains(r"u = \frac{dR}{dt}"),
            "equation latex shown: {out}"
        );
        assert!(
            out.contains("The velocity is"),
            "equation context shown: {out}"
        );
        assert_eq!(render_hits(&[]), "no results\n");
    }

    #[test]
    fn render_entry_shows_full_text_and_citation() {
        let out = render_entry(&chunk_hit().entry);
        assert!(out.contains("c12"));
        assert!(out.contains("A Study (papers/a.pdf) · p.3 · Method > Setup"));
        assert!(
            out.contains("Bubbles grow\nby heat   diffusion."),
            "full text untouched: {out}"
        );
        let e = render_entry(&eq_hit().entry);
        assert!(
            e.contains(r"u = \frac{dR}{dt}")
                && e.contains("The velocity is")
                && e.contains("where u is velocity.")
        );
    }
}
