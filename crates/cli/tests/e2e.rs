//! End-to-end: run the real `razorkb` binary against a temporary corpus.

use razorkb_core::mock::{MockConfig, MockLlama};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::{TempDir, tempdir};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_razorkb"))
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).to_string(),
        String::from_utf8_lossy(&o.stderr).to_string(),
    )
}

/// corpus/{notes.md, paper.pdf} and parsed/paper.json (synthetic MiniCPM-OCR SDK output)
fn setup() -> (TempDir, TempDir) {
    let corpus = tempdir().unwrap();
    let parsed = tempdir().unwrap();
    fs::write(
        corpus.path().join("notes.md"),
        "# My notes\n\nBubble nucleation needs superheat.\n",
    )
    .unwrap();
    fs::write(corpus.path().join("paper.pdf"), b"%PDF-1.4 fake").unwrap();
    let blocks = serde_json::json!([
        {"order": 0, "label": "doc_title", "bbox": [1,2,3,4], "content": "Growth of Vapor Bubbles"},
        {"order": 1, "label": "paragraph_title", "bbox": [1,2,3,4], "content": "2 Model"},
        {"order": 2, "label": "text", "bbox": [1,2,3,4], "content": "The liquid fraction obeys the transport equation:"},
        {"order": 3, "label": "display_formula", "bbox": [1,2,3,4], "content": r"\frac{\partial \alpha_{\mathrm{L}}}{\partial t} = 0"},
        {"order": 4, "label": "text", "bbox": [1,2,3,4], "content": "where alpha is the volume fraction of liquid."}
    ]);
    let doc = serde_json::json!({"status": "Success", "pages": [
        {"metadata": {"page_index": 6}, "ocr": {"image_width": 100, "image_height": 100, "blocks": blocks}}
    ]});
    fs::write(parsed.path().join("paper.json"), doc.to_string()).unwrap();
    (corpus, parsed)
}

fn ingest(corpus: &Path, parsed: &Path) -> Output {
    bin()
        .args([
            "ingest",
            corpus.to_str().unwrap(),
            "--parsed-dir",
            parsed.to_str().unwrap(),
        ])
        .output()
        .unwrap()
}

fn db(corpus: &Path) -> String {
    corpus
        .join(".razorkb/kb.sqlite")
        .to_string_lossy()
        .to_string()
}

fn search_json(corpus: &Path, args: &[&str]) -> Vec<serde_json::Value> {
    let mut cmd = bin();
    cmd.arg("search")
        .args(args)
        .args(["--json", "--db", &db(corpus)]);
    let o = cmd.output().unwrap();
    assert!(o.status.success(), "{:?}", text(&o));
    serde_json::from_slice(&o.stdout).unwrap()
}

#[test]
fn ingest_then_search_returns_cited_results() {
    let (corpus, parsed) = setup();
    let o = ingest(corpus.path(), parsed.path());
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(out.contains("added 2"), "{out}");
    assert!(corpus.path().join(".razorkb/kb.sqlite").exists());

    let hits = search_json(corpus.path(), &["nucleation"]);
    assert_eq!(hits[0]["doc_path"], "notes.md");
    assert_eq!(hits[0]["kind"], "chunk");

    let eq = search_json(corpus.path(), &["alpha_L", "--equations"]);
    assert_eq!(eq.len(), 1);
    assert_eq!(eq[0]["kind"], "equation");
    assert_eq!(eq[0]["doc_path"], "paper.pdf");
    assert_eq!(eq[0]["doc_title"], "Growth of Vapor Bubbles");
    assert_eq!(eq[0]["page_start"], 7, "page_index 6 is page 7");
    assert_eq!(eq[0]["section_path"], serde_json::json!(["2 Model"]));
    assert!(
        eq[0]["before"]
            .as_str()
            .unwrap()
            .contains("transport equation")
    );
}

#[test]
fn second_ingest_is_a_no_op() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let (out, _) = text(&ingest(corpus.path(), parsed.path()));
    assert!(
        out.contains("added 0") && out.contains("unchanged 2"),
        "{out}"
    );
}

#[test]
fn show_prints_the_full_item_by_reference() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let eq = search_json(corpus.path(), &["alpha", "--equations"]);
    let r = eq[0]["ref"].as_str().unwrap().to_string();
    assert!(r.starts_with('e'));
    let o = bin()
        .args(["show", &r, "--db", &db(corpus.path())])
        .output()
        .unwrap();
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(
        out.contains(r"\partial") && out.contains("p.7") && out.contains("transport equation"),
        "{out}"
    );
    let bad = bin()
        .args(["show", "c99999", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(text(&bad).1.contains("not found"), "{:?}", text(&bad));
}

#[test]
fn human_search_output_and_stats() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let o = bin()
        .args(["search", "superheat", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    let (out, _) = text(&o);
    assert!(
        out.contains("1. [c") && out.contains("My notes (notes.md)"),
        "{out}"
    );
    let (stats, _) = text(
        &bin()
            .args(["stats", "--db", &db(corpus.path())])
            .output()
            .unwrap(),
    );
    assert!(
        stats.contains("documents: 2") && stats.contains("equations: 1"),
        "{stats}"
    );
}

#[test]
fn pdf_without_a_configured_parser_fails_that_file_only() {
    let (corpus, _parsed) = setup();
    let o = bin()
        .args(["ingest", corpus.path().to_str().unwrap()])
        .output()
        .unwrap();
    let (out, err) = text(&o);
    assert!(
        out.contains("added 1") && out.contains("failed 1"),
        "{out}{err}"
    );
    assert!(
        out.contains("paper.pdf") && out.contains("--parsed-dir"),
        "failure explains the fix: {out}"
    );
    assert_eq!(
        search_json(corpus.path(), &["nucleation"]).len(),
        1,
        "notes still ingested"
    );
}

#[test]
fn searching_a_missing_database_is_a_clear_error() {
    let d = tempdir().unwrap();
    let o = bin()
        .args([
            "search",
            "x",
            "--db",
            d.path().join("nope.sqlite").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(
        text(&o).1.contains("ingest"),
        "tells the user to ingest first: {:?}",
        text(&o)
    );
}

#[test]
fn ingesting_a_missing_folder_is_a_clear_error() {
    let o = bin().args(["ingest", "/no/such/folder"]).output().unwrap();
    assert!(!o.status.success());
    assert!(text(&o).1.contains("/no/such/folder"));
}

// ---- embeddings, related passages, deep search (against the in-process mock llama-server) ----

fn ingest_with(corpus: &Path, parsed: &Path, extra: &[&str]) -> Output {
    bin()
        .args([
            "ingest",
            corpus.to_str().unwrap(),
            "--parsed-dir",
            parsed.to_str().unwrap(),
        ])
        .args(extra)
        .output()
        .unwrap()
}

fn first_ref(corpus: &Path, query: &str, scope: &str) -> String {
    search_json(corpus, &[query, scope])[0]["ref"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn ingest_with_an_embed_url_embeds_chunks_and_stats_shows_them() {
    let (corpus, parsed) = setup();
    let mock = MockLlama::start(MockConfig::default());
    let o = ingest_with(
        corpus.path(),
        parsed.path(),
        &["--embed-url", &mock.base_url(), "--embed-model", "m1"],
    );
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(
        out.contains("embedded 3 chunks") && out.contains("m1"),
        "{out}"
    );
    let (stats, _) = text(
        &bin()
            .args(["stats", "--db", &db(corpus.path())])
            .output()
            .unwrap(),
    );
    assert!(stats.contains("embeddings: m1=3"), "{stats}");
    let requests = mock.embed_requests();
    let (again, _) = text(&ingest_with(
        corpus.path(),
        parsed.path(),
        &["--embed-url", &mock.base_url(), "--embed-model", "m1"],
    ));
    assert!(again.contains("embedded 0 chunks"), "{again}");
    assert_eq!(
        mock.embed_requests(),
        requests,
        "a re-run makes no embedding requests"
    );
}

#[test]
fn embed_command_backfills_a_database_built_without_embeddings() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let (stats, _) = text(
        &bin()
            .args(["stats", "--db", &db(corpus.path())])
            .output()
            .unwrap(),
    );
    assert!(stats.contains("embeddings: none"), "{stats}");
    let mock = MockLlama::start(MockConfig::default());
    let o = bin()
        .args([
            "embed",
            "--embed-url",
            &mock.base_url(),
            "--embed-model",
            "m1",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(out.contains("embedded 3 chunks"), "{out}");
    let missing = bin()
        .args(["embed", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    assert!(
        text(&missing).1.contains("--embed-url"),
        "{:?}",
        text(&missing)
    );
}

#[test]
fn related_lists_similar_chunks_with_citations_and_needs_no_server() {
    let (corpus, parsed) = setup();
    {
        let mock = MockLlama::start(MockConfig::default());
        ingest_with(
            corpus.path(),
            parsed.path(),
            &["--embed-url", &mock.base_url(), "--embed-model", "m1"],
        );
    } // the model server is gone from here on
    let r = first_ref(corpus.path(), "transport equation", "--chunks");
    let o = bin()
        .args([
            "related",
            &r,
            "--embed-model",
            "m1",
            "-k",
            "2",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(out.contains("related to") && out.contains("1. [c"), "{out}");
    assert!(
        !out.contains(&format!("[{r}]")),
        "the chunk is not related to itself: {out}"
    );
    let j = bin()
        .args([
            "related",
            &r,
            "--embed-model",
            "m1",
            "--json",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    let v: Vec<serde_json::Value> = serde_json::from_slice(&j.stdout).unwrap();
    assert!(!v.is_empty() && v[0]["kind"] == "chunk" && v[0]["doc_path"].is_string());
}

#[test]
fn related_explains_what_is_wrong() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let c = first_ref(corpus.path(), "nucleation", "--chunks");
    let no_vectors = bin()
        .args([
            "related",
            &c,
            "--embed-model",
            "m1",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    assert!(!no_vectors.status.success());
    assert!(
        text(&no_vectors).1.contains("razorkb embed"),
        "{:?}",
        text(&no_vectors)
    );
    let eq = first_ref(corpus.path(), "alpha_L", "--equations");
    let on_equation = bin()
        .args(["related", &eq, "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!on_equation.status.success());
    assert!(
        text(&on_equation).1.contains("chunk"),
        "{:?}",
        text(&on_equation)
    );
}

#[test]
fn deep_search_uses_embeddings_and_the_reranker() {
    let (corpus, parsed) = setup();
    let mock = MockLlama::start(MockConfig::default());
    ingest_with(
        corpus.path(),
        parsed.path(),
        &["--embed-url", &mock.base_url(), "--embed-model", "m1"],
    );
    let url = mock.base_url();
    let o = bin()
        .args([
            "search",
            "bubble nucleation superheat",
            "--deep",
            "--embed-url",
            &url,
            "--embed-model",
            "m1",
        ])
        .args([
            "--rerank-url",
            &url,
            "-k",
            "3",
            "--json",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{:?}", text(&o));
    let hits: Vec<serde_json::Value> = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(hits[0]["doc_path"], "notes.md");
    assert!(
        hits.iter().all(|h| h["kind"] == "chunk"),
        "deep search returns text chunks"
    );
    assert_eq!(mock.rerank_requests(), 1);
    // embedding only: hybrid ranking, no reranker call
    let h = bin()
        .args([
            "search",
            "bubble nucleation superheat",
            "--deep",
            "--embed-url",
            &url,
            "--embed-model",
            "m1",
        ])
        .args(["--json", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(h.status.success());
    assert_eq!(
        mock.rerank_requests(),
        1,
        "no rerank url, no rerank request"
    );
}

#[test]
fn deep_search_without_urls_is_a_clear_error() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let o = bin()
        .args(["search", "x", "--deep", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(text(&o).1.contains("--embed-url"), "{:?}", text(&o));
    let eq = bin()
        .args([
            "search",
            "x",
            "--deep",
            "--equations",
            "--embed-url",
            "http://127.0.0.1:9",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    assert!(!eq.status.success());
    assert!(text(&eq).1.contains("chunks"), "{:?}", text(&eq));
}

#[test]
fn deep_search_falls_back_to_keyword_search_when_the_server_is_down() {
    let (corpus, parsed) = setup();
    ingest(corpus.path(), parsed.path());
    let o = bin()
        .args([
            "search",
            "nucleation",
            "--deep",
            "--embed-url",
            "http://127.0.0.1:9",
            "--json",
            "--db",
            &db(corpus.path()),
        ])
        .output()
        .unwrap();
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    assert!(err.contains("falling back to keyword search"), "{err}");
    let hits: Vec<serde_json::Value> = serde_json::from_str(&out).unwrap();
    assert_eq!(hits[0]["doc_path"], "notes.md");
}

fn figure_corpus() -> (TempDir, TempDir) {
    let corpus = tempdir().unwrap();
    let parsed = tempdir().unwrap();
    fs::write(corpus.path().join("paper.pdf"), b"%PDF-1.4 fake").unwrap();
    let blocks = serde_json::json!([
        {"order": 0, "label": "paragraph_title", "bbox": [1,2,3,4], "content": "3 Results"},
        {"order": 1, "label": "text", "bbox": [1,2,3,4], "content": "The pressure drops sharply at the inlet, see Fig. 2a."},
        {"order": 2, "label": "chart", "bbox": [10,20,110,80], "content": ""},
        {"order": 3, "label": "figure_title", "bbox": [10,90,110,100], "content": "Fig. 2. Pressure along the wall."},
        {"order": 4, "label": "text", "bbox": [1,2,3,4], "content": "Fig. 2b shows the centerline recovery."}
    ]);
    let doc = serde_json::json!({"status": "Success", "pages": [
        {"metadata": {"page_index": 1}, "ocr": {"image_width": 100, "image_height": 100, "blocks": blocks}}
    ]});
    fs::write(parsed.path().join("paper.json"), doc.to_string()).unwrap();
    (corpus, parsed)
}

#[test]
fn figures_are_searched_and_shown_with_the_passages_that_cite_them() {
    let (corpus, parsed) = figure_corpus();
    let o = ingest(corpus.path(), parsed.path());
    assert!(o.status.success(), "{:?}", text(&o));
    assert!(text(&o).0.contains("1 figure"), "{}", text(&o).0);

    let hits = search_json(corpus.path(), &["pressure", "--figures"]);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0]["kind"], "figure");
    let r = hits[0]["ref"].as_str().unwrap().to_string();
    assert!(r.starts_with('f'));
    let by_discussion = search_json(corpus.path(), &["centerline recovery", "--figures"]);
    assert_eq!(by_discussion[0]["ref"], r.as_str());

    let o = bin()
        .args(["show", &r, "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(o.status.success(), "{:?}", text(&o));
    let out = text(&o).0;
    for needle in [
        "Fig. 2",
        "Pressure along the wall",
        "chart",
        "panels a, b",
        "drops sharply",
        "p.2",
    ] {
        assert!(out.contains(needle), "missing {needle:?} in:\n{out}");
    }
    let o = bin()
        .args(["show", "f9999", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!o.status.success());
}

#[test]
fn figures_flag_conflicts_with_other_scopes_and_deep() {
    let (corpus, parsed) = figure_corpus();
    assert!(ingest(corpus.path(), parsed.path()).status.success());
    for extra in [["--equations"], ["--chunks"], ["--deep"]] {
        let o = bin()
            .args([
                "search",
                "pressure",
                "--figures",
                extra[0],
                "--db",
                &db(corpus.path()),
            ])
            .output()
            .unwrap();
        assert!(!o.status.success(), "--figures with {}", extra[0]);
    }
}

#[test]
fn related_rejects_a_figure_reference() {
    let (corpus, parsed) = figure_corpus();
    assert!(ingest(corpus.path(), parsed.path()).status.success());
    let o = bin()
        .args(["related", "f1", "--db", &db(corpus.path())])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(text(&o).1.contains("chunk"), "{}", text(&o).1);
}
