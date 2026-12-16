//! End-to-end: run the real `razorkb` binary against a temporary corpus.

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
