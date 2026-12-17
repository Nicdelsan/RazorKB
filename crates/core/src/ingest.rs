//! Folder -> knowledge base: scan, skip what is unchanged, parse, chunk, store.
//!
//! Failure of one file never aborts the run: it is reported, the file's previous data (if any) is left
//! in place, and because its manifest entry is unchanged it is retried on the next run.

use crate::chunk::{ChunkConfig, chunk_blocks};
use crate::embed::{EmbedError, Embedder};
use crate::figures::extract_figures;
use crate::parse::{ParseError, ParsedDoc, from_markdown, from_sdk_json};
use crate::scan::{ScanError, ScannedFile, SourceKind, plan, scan_folder};
use crate::store::{DocMeta, Store, StoreError};
use std::path::{Path, PathBuf};

/// Bump when parsing/chunking/indexing changes in a way that makes stored data stale.
pub const PIPELINE_VERSION: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error(transparent)]
    Scan(#[from] ScanError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error(transparent)]
    Embed(#[from] EmbedError),
    #[error("{0}")]
    Parser(String),
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Turns one PDF into parsed blocks (OCR, layout, equations...).
pub trait PdfParser {
    fn parse_pdf(&self, path: &Path) -> Result<ParsedDoc, IngestError>;
}

/// Reads precomputed MiniCPM-OCR SDK JSON: `<dir>/<pdf file stem>.json`.
pub struct JsonDirPdfParser {
    pub dir: PathBuf,
}

/// Runs an external command per PDF. `{input}` and `{output}` in `args` are replaced; the command must
/// write MiniCPM-OCR SDK JSON to `{output}`. Example: `minicpmvocr parse {input} --json {output} ...`.
pub struct CommandPdfParser {
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl PdfParser for JsonDirPdfParser {
    fn parse_pdf(&self, path: &Path) -> Result<ParsedDoc, IngestError> {
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let json_path = self.dir.join(format!("{stem}.json"));
        let json = std::fs::read_to_string(&json_path).map_err(|source| IngestError::Io {
            path: json_path,
            source,
        })?;
        Ok(from_sdk_json(&json)?)
    }
}

static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl PdfParser for CommandPdfParser {
    fn parse_pdf(&self, path: &Path) -> Result<ParsedDoc, IngestError> {
        let n = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let out =
            std::env::temp_dir().join(format!("razorkb-{}-{nanos}-{n}.json", std::process::id()));
        let input = path.to_string_lossy();
        let output = out.to_string_lossy();
        let args: Vec<String> = self
            .args
            .iter()
            .map(|a| a.replace("{input}", &input).replace("{output}", &output))
            .collect();
        let name = self.program.display();
        let run = std::process::Command::new(&self.program)
            .args(&args)
            .output()
            .map_err(|e| IngestError::Parser(format!("cannot run {name}: {e}")))?;
        if !run.status.success() {
            let stderr = String::from_utf8_lossy(&run.stderr);
            let tail: String = stderr
                .trim()
                .chars()
                .rev()
                .take(500)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let code = run
                .status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "a signal".into());
            let _ = std::fs::remove_file(&out);
            return Err(IngestError::Parser(format!(
                "{name} exited with {code}: {tail}"
            )));
        }
        let json = std::fs::read_to_string(&out).map_err(|source| IngestError::Io {
            path: out.clone(),
            source,
        });
        let _ = std::fs::remove_file(&out);
        Ok(from_sdk_json(&json?)?)
    }
}

#[derive(Debug, Clone)]
pub struct IngestConfig {
    pub chunk: ChunkConfig,
    pub pipeline_version: u32,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            chunk: ChunkConfig::default(),
            pipeline_version: PIPELINE_VERSION,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
    /// (relative path, reason)
    pub failed: Vec<(PathBuf, String)>,
    /// Chunks embedded during this run (new, edited, or previously unembedded).
    pub embedded: usize,
    /// Figures stored during this run (found in newly parsed documents).
    pub figures: usize,
    /// Why embedding stopped, if it did. Documents are stored and keyword-searchable regardless.
    pub embed_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Start { to_process: usize },
    Processed { path: PathBuf, ok: bool },
    Embedding { done: usize, total: usize },
}

fn process(
    store: &mut Store,
    root: &Path,
    pdf: &dyn PdfParser,
    cfg: &IngestConfig,
    file: &ScannedFile,
) -> Result<usize, IngestError> {
    let abs = root.join(&file.rel_path);
    let doc = match file.kind {
        SourceKind::Pdf => pdf.parse_pdf(&abs)?,
        SourceKind::Markdown | SourceKind::Text => {
            let text = std::fs::read_to_string(&abs).map_err(|source| IngestError::Io {
                path: abs.clone(),
                source,
            })?;
            from_markdown(&text)
        }
    };
    let chunked = chunk_blocks(&doc.blocks, &cfg.chunk);
    let figures = extract_figures(&doc.blocks);
    let pages = doc.blocks.iter().map(|b| b.page).max().unwrap_or(1);
    let title = doc.title.clone().or_else(|| {
        file.rel_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
    });
    store.replace_document_with_figures(
        &DocMeta {
            path: file.rel_path.clone(),
            kind: file.kind,
            hash: file.hash.clone(),
            pipeline_version: cfg.pipeline_version,
            title,
            pages,
        },
        &chunked,
        &figures,
    )?;
    Ok(figures.len())
}

pub fn ingest_folder(
    store: &mut Store,
    root: &Path,
    pdf: &dyn PdfParser,
    cfg: &IngestConfig,
    embedder: Option<&dyn Embedder>,
    progress: &mut dyn FnMut(Event),
) -> Result<Report, IngestError> {
    let scanned = scan_folder(root)?;
    let manifest = store.manifest()?;
    let p = plan(&scanned, &manifest, cfg.pipeline_version);
    let mut report = Report {
        unchanged: p.unchanged.len(),
        ..Report::default()
    };

    for gone in &p.removed {
        if store.remove_document(gone)? {
            report.removed += 1;
        }
    }

    let todo: Vec<(&ScannedFile, bool)> = p
        .new
        .iter()
        .map(|f| (f, true))
        .chain(p.changed.iter().map(|f| (f, false)))
        .collect();
    progress(Event::Start {
        to_process: todo.len(),
    });
    for (file, is_new) in todo {
        match process(store, root, pdf, cfg, file) {
            Ok(n_figures) => {
                report.figures += n_figures;
                if is_new {
                    report.added += 1;
                } else {
                    report.updated += 1;
                }
                progress(Event::Processed {
                    path: file.rel_path.clone(),
                    ok: true,
                });
            }
            Err(e) => {
                report.failed.push((file.rel_path.clone(), e.to_string()));
                progress(Event::Processed {
                    path: file.rel_path.clone(),
                    ok: false,
                });
            }
        }
    }
    if let Some(e) = embedder {
        let mut on_progress = |done, total| progress(Event::Embedding { done, total });
        match embed_missing(store, e, &mut on_progress) {
            Ok(n) => report.embedded = n,
            Err(err) => report.embed_error = Some(err.to_string()),
        }
    }
    Ok(report)
}

/// Embed every chunk that has no vector yet for `embedder.model_id()`; returns how many were embedded.
/// `progress(done, total)` is called after each batch.
pub fn embed_missing(
    store: &mut Store,
    embedder: &dyn Embedder,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<usize, IngestError> {
    const BATCH: usize = 32;
    let model = embedder.model_id().to_string();
    let todo = store.chunks_missing_embeddings(&model)?;
    let total = todo.len();
    let mut done = 0;
    for batch in todo.chunks(BATCH) {
        let texts: Vec<String> = batch.iter().map(|i| i.text.clone()).collect();
        let vectors = embedder.embed_documents(&texts)?;
        let items: Vec<(i64, Vec<f32>)> = batch.iter().map(|i| i.id).zip(vectors).collect();
        store.set_chunk_embeddings(&model, &items)?;
        done += batch.len();
        progress(done, total);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Scope;
    use std::cell::Cell;
    use std::fs;
    use tempfile::tempdir;

    /// Minimal SDK JSON with one title, one text block and one equation.
    fn sdk_json(title: &str, body: &str, latex: &str) -> String {
        let blocks = serde_json::json!([
            {"order": 0, "label": "doc_title", "bbox": [1,2,3,4], "content": title},
            {"order": 1, "label": "text", "bbox": [1,2,3,4], "content": body},
            {"order": 2, "label": "display_formula", "bbox": [1,2,3,4], "content": latex},
        ]);
        serde_json::json!({"status": "Success", "pages": [
            {"metadata": {"page_index": 0}, "ocr": {"image_width": 100, "image_height": 100, "blocks": blocks}}
        ]})
        .to_string()
    }

    /// Counts calls so tests can prove unchanged files are not re-parsed.
    struct Fake {
        calls: Cell<usize>,
        fail_for: Option<&'static str>,
    }
    impl Fake {
        fn new() -> Self {
            Self {
                calls: Cell::new(0),
                fail_for: None,
            }
        }
    }
    impl PdfParser for Fake {
        fn parse_pdf(&self, path: &Path) -> Result<ParsedDoc, IngestError> {
            self.calls.set(self.calls.get() + 1);
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if self.fail_for == Some(name.as_str()) {
                return Err(IngestError::Parser(format!("cannot parse {name}")));
            }
            Ok(from_sdk_json(&sdk_json(
                "Fake Paper",
                &format!("Body of {name} about cavitation."),
                r"\alpha_{\mathrm{L}}=1",
            ))?)
        }
    }

    fn run(store: &mut Store, root: &Path, pdf: &dyn PdfParser) -> Report {
        ingest_folder(
            store,
            root,
            pdf,
            &IngestConfig::default(),
            None,
            &mut |_| {},
        )
        .unwrap()
    }

    fn corpus() -> tempfile::TempDir {
        let d = tempdir().unwrap();
        fs::write(
            d.path().join("notes.md"),
            "# My notes\n\nBubble nucleation needs superheat.\n",
        )
        .unwrap();
        fs::write(d.path().join("a.pdf"), b"%PDF fake").unwrap();
        d
    }

    // ---- full runs ----

    #[test]
    fn first_run_adds_everything_and_it_is_searchable() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake::new();
        let r = run(&mut s, d.path(), &fake);
        assert_eq!((r.added, r.updated, r.unchanged, r.removed), (2, 0, 0, 0));
        assert!(r.failed.is_empty());
        let notes = s.search("nucleation", 5, Scope::Chunks).unwrap();
        assert_eq!(notes[0].entry.citation.doc_path, "notes.md");
        assert_eq!(
            notes[0].entry.citation.doc_title.as_deref(),
            Some("My notes")
        );
        let pdf = s.search("alpha_L", 5, Scope::Equations).unwrap();
        assert_eq!(pdf[0].entry.citation.doc_path, "a.pdf");
        assert_eq!(
            pdf[0].entry.citation.doc_title.as_deref(),
            Some("Fake Paper")
        );
        assert_eq!(s.stats().unwrap().documents, 2);
    }

    #[test]
    fn second_run_is_a_no_op_and_parses_nothing() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake::new();
        run(&mut s, d.path(), &fake);
        let calls_after_first = fake.calls.get();
        let r = run(&mut s, d.path(), &fake);
        assert_eq!((r.added, r.updated, r.unchanged, r.removed), (0, 0, 2, 0));
        assert_eq!(
            fake.calls.get(),
            calls_after_first,
            "unchanged PDF must not be re-parsed"
        );
    }

    #[test]
    fn edited_file_is_updated_and_old_content_disappears() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake::new();
        run(&mut s, d.path(), &fake);
        fs::write(
            d.path().join("notes.md"),
            "# My notes\n\nTurbulence closure models.\n",
        )
        .unwrap();
        let r = run(&mut s, d.path(), &fake);
        assert_eq!((r.added, r.updated, r.unchanged), (0, 1, 1));
        assert!(s.search("nucleation", 5, Scope::All).unwrap().is_empty());
        assert_eq!(s.search("turbulence", 5, Scope::All).unwrap().len(), 1);
    }

    #[test]
    fn deleted_file_is_removed_from_the_knowledge_base() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake::new();
        run(&mut s, d.path(), &fake);
        fs::remove_file(d.path().join("a.pdf")).unwrap();
        let r = run(&mut s, d.path(), &fake);
        assert_eq!((r.removed, r.unchanged), (1, 1));
        assert!(s.search("cavitation", 5, Scope::All).unwrap().is_empty());
        assert_eq!(s.stats().unwrap().documents, 1);
    }

    #[test]
    fn pipeline_version_bump_reprocesses_everything() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake::new();
        run(&mut s, d.path(), &fake);
        let cfg = IngestConfig {
            pipeline_version: PIPELINE_VERSION + 1,
            ..IngestConfig::default()
        };
        let r = ingest_folder(&mut s, d.path(), &fake, &cfg, None, &mut |_| {}).unwrap();
        assert_eq!((r.updated, r.unchanged), (2, 0));
    }

    // ---- failures ----

    #[test]
    fn one_bad_pdf_does_not_stop_the_others_and_is_retried_next_time() {
        let d = corpus();
        fs::write(d.path().join("bad.pdf"), b"%PDF broken").unwrap();
        let mut s = Store::open_in_memory().unwrap();
        let fake = Fake {
            calls: Cell::new(0),
            fail_for: Some("bad.pdf"),
        };
        let r = run(&mut s, d.path(), &fake);
        assert_eq!(r.added, 2, "notes.md and a.pdf still ingested");
        assert_eq!(r.failed.len(), 1);
        assert_eq!(r.failed[0].0, PathBuf::from("bad.pdf"));
        assert!(r.failed[0].1.contains("cannot parse bad.pdf"));
        assert!(!s.manifest().unwrap().contains_key(Path::new("bad.pdf")));
        let before = fake.calls.get();
        let r2 = run(&mut s, d.path(), &fake);
        assert_eq!(r2.failed.len(), 1);
        assert_eq!(
            fake.calls.get(),
            before + 1,
            "only the failed file is retried"
        );
    }

    #[test]
    fn failing_to_reparse_an_edited_pdf_keeps_its_old_data() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        run(&mut s, d.path(), &Fake::new());
        fs::write(d.path().join("a.pdf"), b"%PDF edited").unwrap();
        let broken = Fake {
            calls: Cell::new(0),
            fail_for: Some("a.pdf"),
        };
        let r = run(&mut s, d.path(), &broken);
        assert_eq!(r.failed.len(), 1);
        assert_eq!(
            s.search("cavitation", 5, Scope::All).unwrap().len(),
            2,
            "old content (chunk + equation) kept"
        );
    }

    // ---- progress ----

    #[test]
    fn progress_events_cover_every_processed_file() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let mut events = Vec::new();
        ingest_folder(
            &mut s,
            d.path(),
            &Fake::new(),
            &IngestConfig::default(),
            None,
            &mut |e| events.push(e),
        )
        .unwrap();
        assert_eq!(events[0], Event::Start { to_process: 2 });
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Processed { ok: true, .. }))
                .count(),
            2
        );
    }

    // ---- embeddings ----

    use crate::embed::HttpEmbedder;
    use crate::mock::{MockConfig, MockLlama};

    fn run_embed(store: &mut Store, root: &Path, e: &dyn Embedder) -> Report {
        ingest_folder(
            store,
            root,
            &Fake::new(),
            &IngestConfig::default(),
            Some(e),
            &mut |_| {},
        )
        .unwrap()
    }

    #[test]
    fn ingest_embeds_every_chunk_for_the_model_and_a_rerun_embeds_nothing() {
        let d = corpus();
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m1");
        let mut s = Store::open_in_memory().unwrap();
        let r = run_embed(&mut s, d.path(), &e);
        let chunks = s.stats().unwrap().chunks as usize;
        assert!(chunks >= 2);
        assert_eq!(r.embedded, chunks);
        assert!(r.embed_error.is_none());
        assert_eq!(
            s.embedding_stats().unwrap(),
            vec![("m1".to_string(), chunks as u64)]
        );
        let requests = mock.embed_requests();
        let r2 = run_embed(&mut s, d.path(), &e);
        assert_eq!(r2.embedded, 0);
        assert_eq!(
            mock.embed_requests(),
            requests,
            "nothing new, no embedding requests"
        );
    }

    #[test]
    fn only_the_edited_documents_new_chunks_are_embedded() {
        let d = corpus();
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m1");
        let mut s = Store::open_in_memory().unwrap();
        run_embed(&mut s, d.path(), &e);
        fs::write(
            d.path().join("notes.md"),
            "# My notes\n\nTurbulence closure models.\n",
        )
        .unwrap();
        let r = run_embed(&mut s, d.path(), &e);
        assert_eq!(
            (r.updated, r.embedded),
            (1, 1),
            "one edited note = one new chunk; the PDF is untouched"
        );
    }

    #[test]
    fn embedding_text_carries_the_section_title() {
        let d = corpus();
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m1");
        let mut s = Store::open_in_memory().unwrap();
        run_embed(&mut s, d.path(), &e);
        assert!(
            mock.received_inputs()
                .iter()
                .any(|i| i == "My notes\nBubble nucleation needs superheat."),
            "{:?}",
            mock.received_inputs()
        );
    }

    #[test]
    fn backfill_embeds_documents_ingested_without_an_embedder() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        run(&mut s, d.path(), &Fake::new());
        assert!(s.embedding_stats().unwrap().is_empty());
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m1");
        let mut seen = Vec::new();
        let n = embed_missing(&mut s, &e, &mut |done, total| seen.push((done, total))).unwrap();
        assert_eq!(n as u64, s.stats().unwrap().chunks);
        assert_eq!(seen.last().copied(), Some((n, n)), "progress ends at total");
        assert!(seen.windows(2).all(|w| w[0].0 < w[1].0));
    }

    #[test]
    fn a_second_model_adds_vectors_next_to_the_first() {
        let d = corpus();
        let mock = MockLlama::start(MockConfig::default());
        let mut s = Store::open_in_memory().unwrap();
        run_embed(&mut s, d.path(), &HttpEmbedder::new(&mock.base_url(), "m1"));
        let r = run_embed(&mut s, d.path(), &HttpEmbedder::new(&mock.base_url(), "m2"));
        assert_eq!(r.embedded as u64, s.stats().unwrap().chunks);
        assert_eq!(s.embedding_stats().unwrap().len(), 2);
    }

    #[test]
    fn a_dead_embedding_server_does_not_lose_the_documents() {
        let d = corpus();
        let e = HttpEmbedder::new("http://127.0.0.1:9", "m1");
        let mut s = Store::open_in_memory().unwrap();
        let r = run_embed(&mut s, d.path(), &e);
        assert_eq!(r.added, 2, "documents are still ingested");
        assert_eq!(r.embedded, 0);
        assert!(
            r.embed_error.as_deref().unwrap().contains("127.0.0.1:9"),
            "{:?}",
            r.embed_error
        );
        assert_eq!(
            s.search("nucleation", 5, Scope::Chunks).unwrap().len(),
            1,
            "keyword search works"
        );
    }

    #[test]
    fn embedding_progress_events_are_reported() {
        let d = corpus();
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m1");
        let mut s = Store::open_in_memory().unwrap();
        let mut events = Vec::new();
        ingest_folder(
            &mut s,
            d.path(),
            &Fake::new(),
            &IngestConfig::default(),
            Some(&e),
            &mut |ev| events.push(ev),
        )
        .unwrap();
        let last = events.iter().rev().find_map(|ev| {
            if let Event::Embedding { done, total } = ev {
                Some((*done, *total))
            } else {
                None
            }
        });
        let total = s.stats().unwrap().chunks as usize;
        assert_eq!(last, Some((total, total)));
    }

    // ---- figures ----

    fn figure_json() -> String {
        serde_json::json!({"status": "Success", "pages": [{
            "metadata": {"page_index": 1},
            "ocr": {"image_width": 100, "image_height": 100, "blocks": [
                {"order": 0, "label": "paragraph_title", "bbox": [1,2,3,4], "content": "3 Results"},
                {"order": 1, "label": "text", "bbox": [1,2,3,4], "content": "The pressure drops sharply at the inlet, see Fig. 2a."},
                {"order": 2, "label": "chart", "bbox": [10,20,110,80], "content": "<table><tr><td>untrusted</td></tr></table>"},
                {"order": 3, "label": "figure_title", "bbox": [10,90,110,100], "content": "Fig. 2. Pressure along the wall: (a) near wall."},
                {"order": 4, "label": "text", "bbox": [1,2,3,4], "content": "Fig. 2b shows the centerline recovery."}
            ]}
        }]})
        .to_string()
    }

    struct FigureParser;
    impl PdfParser for FigureParser {
        fn parse_pdf(&self, _path: &Path) -> Result<ParsedDoc, IngestError> {
            Ok(from_sdk_json(&figure_json())?)
        }
    }

    #[test]
    fn ingest_stores_figures_and_links_the_paragraphs_that_cite_them() {
        let d = tempdir().unwrap();
        fs::write(d.path().join("a.pdf"), b"%PDF").unwrap();
        let mut s = Store::open_in_memory().unwrap();
        let r = ingest_folder(
            &mut s,
            d.path(),
            &FigureParser,
            &IngestConfig::default(),
            None,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!((r.added, r.figures), (1, 1));
        let figs = s.document_figures("a.pdf").unwrap();
        assert_eq!(figs.len(), 1);
        let f = &figs[0];
        assert_eq!(
            (f.label.as_str(), f.citation.page_start),
            ("Fig. 2", 2),
            "page_index 1 is page 2"
        );
        assert_eq!(f.kind, crate::figures::FigureKind::Chart);
        assert_eq!(f.citing[0].panels, vec!["a", "b"]);
        assert_eq!(f.citation.section_path, vec!["3 Results"]);
        assert_eq!(
            s.search_figures("pressure drops sharply", 3).unwrap()[0]
                .entry
                .id,
            f.id
        );
        let again = ingest_folder(
            &mut s,
            d.path(),
            &FigureParser,
            &IngestConfig::default(),
            None,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(
            (again.unchanged, again.figures),
            (1, 0),
            "nothing re-parsed, nothing re-stored"
        );
    }

    #[test]
    fn documents_without_figures_report_none() {
        let d = corpus();
        let mut s = Store::open_in_memory().unwrap();
        let r = run(&mut s, d.path(), &Fake::new());
        assert_eq!(r.figures, 0);
    }

    // ---- parsers ----

    #[test]
    fn json_dir_parser_reads_the_matching_file() {
        let d = tempdir().unwrap();
        fs::write(
            d.path().join("paper.json"),
            sdk_json("T", "hello world", "x=1"),
        )
        .unwrap();
        let p = JsonDirPdfParser {
            dir: d.path().to_path_buf(),
        };
        let doc = p.parse_pdf(Path::new("/anywhere/paper.pdf")).unwrap();
        assert_eq!(doc.title.as_deref(), Some("T"));
    }

    #[test]
    fn json_dir_parser_names_the_missing_file() {
        let d = tempdir().unwrap();
        let p = JsonDirPdfParser {
            dir: d.path().to_path_buf(),
        };
        let err = p.parse_pdf(Path::new("nope.pdf")).unwrap_err().to_string();
        assert!(err.contains("nope.json"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn command_parser_runs_the_program_and_reads_its_output() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempdir().unwrap();
        let script = d.path().join("fake_ocr.sh");
        let json = sdk_json("From Command", "text from the command", "y=2");
        fs::write(
            &script,
            format!("#!/bin/sh\ncat > \"$2\" <<'EOF'\n{json}\nEOF\n"),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let p = CommandPdfParser {
            program: script,
            args: vec!["{input}".into(), "{output}".into()],
        };
        let doc = p.parse_pdf(Path::new("whatever.pdf")).unwrap();
        assert_eq!(doc.title.as_deref(), Some("From Command"));
    }

    #[cfg(unix)]
    #[test]
    fn command_parser_reports_failure_with_stderr() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempdir().unwrap();
        let script = d.path().join("failing.sh");
        fs::write(
            &script,
            "#!/bin/sh\necho 'model server unreachable' >&2\nexit 3\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let p = CommandPdfParser {
            program: script,
            args: vec!["{input}".into(), "{output}".into()],
        };
        let err = p.parse_pdf(Path::new("x.pdf")).unwrap_err().to_string();
        assert!(err.contains("model server unreachable"), "{err}");
        assert!(err.contains('3'), "exit code shown: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn command_parser_missing_program_is_an_error_not_a_panic() {
        let p = CommandPdfParser {
            program: "/no/such/program".into(),
            args: vec![],
        };
        assert!(p.parse_pdf(Path::new("x.pdf")).is_err());
    }
}
