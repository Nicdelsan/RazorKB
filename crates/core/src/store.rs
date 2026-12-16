//! SQLite store: documents, chunks, equations, full-text search with exact citations.
//!
//! One file holds everything. Search is BM25 over FTS5 tables that contain *pre-tokenized* text
//! (see `tokenize`), so LaTeX, plain words and unicode spellings of a symbol all match each other.
//! Every hit carries a `Citation` (document, page span, section path).

use crate::chunk::Chunked;
use crate::scan::{CacheEntry, Manifest, SourceKind};
use crate::tokenize::{tokenize_latex, tokenize_text};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// What is stored per document besides its chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct DocMeta {
    /// Path relative to the corpus root (the key used by the scan manifest).
    pub path: PathBuf,
    pub kind: SourceKind,
    pub hash: String,
    pub pipeline_version: u32,
    pub title: Option<String>,
    pub pages: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Citation {
    pub doc_path: String,
    pub doc_title: Option<String>,
    pub page_start: u32,
    pub page_end: u32,
    pub section_path: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitKind {
    Chunk,
    Equation,
}

/// A stored chunk or equation with its citation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub kind: HitKind,
    pub id: i64,
    pub citation: Citation,
    /// Chunk text, or the equation's LaTeX.
    pub text: String,
    /// Equation context (empty for chunks).
    pub before: String,
    pub after: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub entry: Entry,
    /// Higher is better. BM25 for single-kind searches, reciprocal-rank fusion for `Scope::All`.
    pub score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    All,
    Chunks,
    Equations,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    pub documents: u64,
    pub chunks: u64,
    pub equations: u64,
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, hash TEXT NOT NULL,
  pipeline_version INTEGER NOT NULL, title TEXT, pages INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, text TEXT NOT NULL, section_path TEXT NOT NULL,
  page_start INTEGER NOT NULL, page_end INTEGER NOT NULL, blocks TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS equations(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE, idx INTEGER NOT NULL,
  latex TEXT NOT NULL, page INTEGER NOT NULL, section_path TEXT NOT NULL,
  before_text TEXT NOT NULL, after_text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS equations_doc ON equations(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(body, tokenize = "unicode61 tokenchars '_.'");
CREATE VIRTUAL TABLE IF NOT EXISTS equation_fts USING fts5(latex, context, tokenize = "unicode61 tokenchars '_.'");
PRAGMA user_version = 1;
"#;

/// Reciprocal-rank-fusion constant.
const RRF_K: f64 = 60.0;

fn kind_str(k: SourceKind) -> &'static str {
    match k {
        SourceKind::Pdf => "pdf",
        SourceKind::Markdown => "markdown",
        SourceKind::Text => "text",
    }
}

/// FTS5 MATCH expression: every token quoted (so operators and punctuation in user input are inert),
/// OR-ed together so BM25 ranks partial matches instead of requiring all words.
fn match_expr(query: &str) -> Option<String> {
    let mut seen = std::collections::HashSet::new();
    let toks: Vec<String> = tokenize_text(query)
        .into_iter()
        .map(|t| t.replace('"', ""))
        .filter(|t| !t.is_empty() && seen.insert(t.clone()))
        .map(|t| format!("\"{t}\""))
        .collect();
    (!toks.is_empty()).then(|| toks.join(" OR "))
}

fn remove_rows(tx: &Transaction, path: &Path) -> Result<bool> {
    let id: Option<i64> = tx
        .query_row(
            "SELECT id FROM documents WHERE path = ?1",
            [path.to_string_lossy()],
            |r| r.get(0),
        )
        .optional()?;
    let Some(id) = id else { return Ok(false) };
    tx.execute(
        "DELETE FROM chunk_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?1)",
        [id],
    )?;
    tx.execute(
        "DELETE FROM equation_fts WHERE rowid IN (SELECT id FROM equations WHERE doc_id = ?1)",
        [id],
    )?;
    tx.execute("DELETE FROM documents WHERE id = ?1", [id])?;
    Ok(true)
}

/// Summary of one stored document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocInfo {
    pub path: String,
    pub kind: String,
    pub title: Option<String>,
    pub pages: u32,
    pub chunks: u64,
    pub equations: u64,
}

pub struct Store {
    conn: Connection,
}

impl Store {
    fn init(conn: Connection) -> Result<Store> {
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA synchronous = NORMAL;")?;
        conn.execute_batch(SCHEMA)?;
        Ok(Store { conn })
    }

    pub fn open(path: &Path) -> Result<Store> {
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode = WAL;")?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Store> {
        Self::init(Connection::open_in_memory()?)
    }

    /// path -> (hash, pipeline version) of everything stored, for `scan::plan`.
    pub fn manifest(&self) -> Result<Manifest> {
        let mut st = self
            .conn
            .prepare("SELECT path, hash, pipeline_version FROM documents")?;
        let rows = st.query_map([], |r| {
            Ok((
                PathBuf::from(r.get::<_, String>(0)?),
                CacheEntry {
                    hash: r.get(1)?,
                    pipeline_version: r.get(2)?,
                },
            ))
        })?;
        Ok(rows.collect::<std::result::Result<Manifest, _>>()?)
    }

    /// Replace (or insert) a document and all of its chunks and equations atomically.
    pub fn replace_document(&mut self, meta: &DocMeta, chunked: &Chunked) -> Result<i64> {
        let tx = self.conn.transaction()?;
        remove_rows(&tx, &meta.path)?;
        tx.execute(
            "INSERT INTO documents(path, kind, hash, pipeline_version, title, pages) VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                meta.path.to_string_lossy(),
                kind_str(meta.kind),
                meta.hash,
                meta.pipeline_version,
                meta.title,
                meta.pages
            ],
        )?;
        let doc_id = tx.last_insert_rowid();

        let mut chunk_ids = Vec::with_capacity(chunked.chunks.len());
        for (i, ch) in chunked.chunks.iter().enumerate() {
            tx.execute(
                "INSERT INTO chunks(doc_id, idx, text, section_path, page_start, page_end, blocks) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                params![
                    doc_id,
                    i as i64,
                    ch.text,
                    serde_json::to_string(&ch.section_path)?,
                    ch.page_start,
                    ch.page_end,
                    serde_json::to_string(&ch.blocks)?
                ],
            )?;
            let id = tx.last_insert_rowid();
            chunk_ids.push(id);
            let mut toks = tokenize_text(&ch.text);
            toks.extend(tokenize_text(&ch.section_path.join(" ")));
            tx.execute(
                "INSERT INTO chunk_fts(rowid, body) VALUES (?1, ?2)",
                params![id, toks.join(" ")],
            )?;
        }

        for (i, e) in chunked.equations.iter().enumerate() {
            tx.execute(
                "INSERT INTO equations(doc_id, chunk_id, idx, latex, page, section_path, before_text, after_text) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
                params![
                    doc_id,
                    chunk_ids[e.chunk_index],
                    i as i64,
                    e.latex,
                    e.page,
                    serde_json::to_string(&e.section_path)?,
                    e.before,
                    e.after
                ],
            )?;
            let id = tx.last_insert_rowid();
            let context = format!("{} {} {}", e.before, e.after, e.section_path.join(" "));
            tx.execute(
                "INSERT INTO equation_fts(rowid, latex, context) VALUES (?1, ?2, ?3)",
                params![
                    id,
                    tokenize_latex(&e.latex).join(" "),
                    tokenize_text(&context).join(" ")
                ],
            )?;
        }
        tx.commit()?;
        Ok(doc_id)
    }

    /// Remove a document and everything derived from it. Returns whether it existed.
    pub fn remove_document(&mut self, path: &Path) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let existed = remove_rows(&tx, path)?;
        tx.commit()?;
        Ok(existed)
    }

    fn ranked(&self, sql: &str, expr: &str, limit: usize) -> Result<Vec<(i64, f64)>> {
        let mut st = self.conn.prepare(sql)?;
        let rows = st.query_map(params![expr, limit as i64], |r| {
            Ok((r.get::<_, i64>(0)?, -r.get::<_, f64>(1)?))
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn search(&self, query: &str, limit: usize, scope: Scope) -> Result<Vec<Hit>> {
        let Some(expr) = match_expr(query) else {
            return Ok(Vec::new());
        };
        if limit == 0 {
            return Ok(Vec::new());
        }
        let chunk_rows = if scope != Scope::Equations {
            self.ranked(
                "SELECT rowid, bm25(chunk_fts) FROM chunk_fts WHERE chunk_fts MATCH ?1 ORDER BY bm25(chunk_fts) LIMIT ?2",
                &expr,
                limit,
            )?
        } else {
            Vec::new()
        };
        let eq_rows = if scope != Scope::Chunks {
            self.ranked(
                "SELECT rowid, bm25(equation_fts, 3.0, 1.0) FROM equation_fts WHERE equation_fts MATCH ?1 ORDER BY bm25(equation_fts, 3.0, 1.0) LIMIT ?2",
                &expr,
                limit,
            )?
        } else {
            Vec::new()
        };

        let fuse = scope == Scope::All;
        let mut hits = Vec::new();
        for (rank, (id, bm25)) in chunk_rows.into_iter().enumerate() {
            if let Some(entry) = self.chunk(id)? {
                hits.push(Hit {
                    entry,
                    score: if fuse {
                        1.0 / (RRF_K + rank as f64 + 1.0)
                    } else {
                        bm25
                    },
                });
            }
        }
        for (rank, (id, bm25)) in eq_rows.into_iter().enumerate() {
            if let Some(entry) = self.equation(id)? {
                hits.push(Hit {
                    entry,
                    score: if fuse {
                        1.0 / (RRF_K + rank as f64 + 1.0)
                    } else {
                        bm25
                    },
                });
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn chunk(&self, id: i64) -> Result<Option<Entry>> {
        self.conn
            .query_row(
                "SELECT c.text, c.section_path, c.page_start, c.page_end, d.path, d.title
                 FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id = ?1",
                [id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, u32>(2)?,
                        r.get::<_, u32>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, Option<String>>(5)?,
                    ))
                },
            )
            .optional()?
            .map(|(text, sp, p0, p1, path, title)| -> Result<Entry> {
                Ok(Entry {
                    kind: HitKind::Chunk,
                    id,
                    citation: Citation {
                        doc_path: path,
                        doc_title: title,
                        page_start: p0,
                        page_end: p1,
                        section_path: serde_json::from_str(&sp)?,
                    },
                    text,
                    before: String::new(),
                    after: String::new(),
                })
            })
            .transpose()
    }

    pub fn equation(&self, id: i64) -> Result<Option<Entry>> {
        self
            .conn
            .query_row(
                "SELECT e.latex, e.page, e.section_path, e.before_text, e.after_text, d.path, d.title
                 FROM equations e JOIN documents d ON d.id = e.doc_id WHERE e.id = ?1",
                [id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, u32>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, Option<String>>(6)?,
                    ))
                },
            )
            .optional()?
            .map(|(latex, page, sp, before, after, path, title)| -> Result<Entry> {
                Ok(Entry {
                    kind: HitKind::Equation,
                    id,
                    citation: Citation {
                        doc_path: path,
                        doc_title: title,
                        page_start: page,
                        page_end: page,
                        section_path: serde_json::from_str(&sp)?,
                    },
                    text: latex,
                    before,
                    after,
                })
            })
            .transpose()
    }

    /// All documents with their chunk and equation counts, ordered by path.
    pub fn documents(&self) -> Result<Vec<DocInfo>> {
        self.doc_query("", [])
    }

    pub fn document(&self, path: &str) -> Result<Option<DocInfo>> {
        Ok(self
            .doc_query("WHERE d.path = ?1", [path])?
            .into_iter()
            .next())
    }

    fn doc_query<P: rusqlite::Params>(&self, filter: &str, params: P) -> Result<Vec<DocInfo>> {
        let sql = format!(
            "SELECT d.path, d.kind, d.title, d.pages,
                    (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id),
                    (SELECT count(*) FROM equations e WHERE e.doc_id = d.id)
             FROM documents d {filter} ORDER BY d.path"
        );
        let mut st = self.conn.prepare(&sql)?;
        let rows = st.query_map(params, |r| {
            Ok(DocInfo {
                path: r.get(0)?,
                kind: r.get(1)?,
                title: r.get(2)?,
                pages: r.get(3)?,
                chunks: r.get::<_, i64>(4)? as u64,
                equations: r.get::<_, i64>(5)? as u64,
            })
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn stats(&self) -> Result<Stats> {
        let n = |t: &str| -> Result<u64> {
            let count: i64 =
                self.conn
                    .query_row(&format!("SELECT count(*) FROM {t}"), [], |r| r.get(0))?;
            Ok(count as u64)
        };
        Ok(Stats {
            documents: n("documents")?,
            chunks: n("chunks")?,
            equations: n("equations")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Block, BlockKind, ChunkConfig, chunk_blocks};
    use crate::scan::{ScannedFile, plan};
    use tempfile::tempdir;

    fn blk(kind: BlockKind, page: u32, content: &str) -> Block {
        Block {
            kind,
            page,
            content: content.into(),
            latex: None,
            bbox: None,
        }
    }
    fn txt(page: u32, s: &str) -> Block {
        blk(BlockKind::Text, page, s)
    }
    fn head(s: &str) -> Block {
        blk(BlockKind::Heading(1), 1, s)
    }
    fn eq(page: u32, latex: &str) -> Block {
        Block {
            latex: Some(latex.into()),
            ..blk(BlockKind::Equation, page, latex)
        }
    }
    fn chunked(blocks: &[Block]) -> Chunked {
        chunk_blocks(blocks, &ChunkConfig::default())
    }
    fn meta(path: &str, hash: &str) -> DocMeta {
        DocMeta {
            path: path.into(),
            kind: SourceKind::Pdf,
            hash: hash.into(),
            pipeline_version: 1,
            title: Some(format!("Title of {path}")),
            pages: 4,
        }
    }
    fn store_with(docs: &[(&str, Vec<Block>)]) -> Store {
        let mut s = Store::open_in_memory().unwrap();
        for (path, blocks) in docs {
            s.replace_document(&meta(path, "h"), &chunked(blocks))
                .unwrap();
        }
        s
    }
    fn texts(hits: &[Hit]) -> Vec<String> {
        hits.iter().map(|h| h.entry.text.clone()).collect()
    }

    // ---- basics ----

    #[test]
    fn fresh_store_is_empty() {
        let s = Store::open_in_memory().unwrap();
        assert_eq!(s.stats().unwrap(), Stats::default());
        assert!(s.search("anything", 10, Scope::All).unwrap().is_empty());
        assert!(s.manifest().unwrap().is_empty());
    }

    #[test]
    fn inserted_document_is_searchable_with_a_full_citation() {
        let s = store_with(&[(
            "papers/a.pdf",
            vec![
                head("Method"),
                txt(2, "Bubbles grow by heat diffusion in superheated liquid."),
            ],
        )]);
        let hits = s.search("heat diffusion", 10, Scope::All).unwrap();
        assert_eq!(hits.len(), 1);
        let h = &hits[0];
        assert_eq!(h.entry.kind, HitKind::Chunk);
        assert!(
            h.score > 0.0,
            "score must be positive-is-better: {}",
            h.score
        );
        assert!(h.entry.text.contains("heat diffusion"));
        let c = &h.entry.citation;
        assert_eq!(c.doc_path, "papers/a.pdf");
        assert_eq!(c.doc_title.as_deref(), Some("Title of papers/a.pdf"));
        assert_eq!((c.page_start, c.page_end), (2, 2));
        assert_eq!(c.section_path, vec!["Method"]);
        assert_eq!(
            s.stats().unwrap(),
            Stats {
                documents: 1,
                chunks: 1,
                equations: 0
            }
        );
    }

    #[test]
    fn search_is_case_insensitive() {
        let s = store_with(&[("a.pdf", vec![txt(1, "Superheated liquid grows bubbles.")])]);
        assert_eq!(s.search("SUPERHEATED", 5, Scope::All).unwrap().len(), 1);
    }

    #[test]
    fn section_titles_are_searchable() {
        let s = store_with(&[(
            "a.pdf",
            vec![head("Numerical Method"), txt(1, "Nothing relevant here.")],
        )]);
        assert_eq!(s.search("numerical", 5, Scope::Chunks).unwrap().len(), 1);
    }

    #[test]
    fn numbers_and_decimals_match() {
        let s = store_with(&[(
            "a.pdf",
            vec![txt(1, "The cavitation number K was 1.64 in this run.")],
        )]);
        assert_eq!(s.search("1.64", 5, Scope::All).unwrap().len(), 1);
    }

    #[test]
    fn chunk_spanning_pages_reports_the_span() {
        let s = store_with(&[(
            "a.pdf",
            vec![txt(3, "Alpha beta gamma."), txt(4, "Delta epsilon.")],
        )]);
        let h = &s.search("gamma", 5, Scope::All).unwrap()[0];
        assert_eq!(
            (h.entry.citation.page_start, h.entry.citation.page_end),
            (3, 4)
        );
    }

    // ---- ranking and limits ----

    #[test]
    fn bm25_ranks_the_more_relevant_chunk_first() {
        let s = store_with(&[
            (
                "weak.pdf",
                vec![txt(
                    1,
                    "A long passage about flow in a nozzle with only one mention of cavitation among many other unrelated words about pipes and valves",
                )],
            ),
            (
                "strong.pdf",
                vec![txt(1, "cavitation cavitation cavitation in the nozzle")],
            ),
        ]);
        let hits = s.search("cavitation", 10, Scope::Chunks).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].entry.citation.doc_path, "strong.pdf");
        assert!(hits[0].score >= hits[1].score);
    }

    #[test]
    fn limit_is_respected() {
        let docs: Vec<(String, Vec<Block>)> = (0..5)
            .map(|i| (format!("d{i}.pdf"), vec![txt(1, "shared keyword here")]))
            .collect();
        let mut s = Store::open_in_memory().unwrap();
        for (p, b) in &docs {
            s.replace_document(&meta(p, "h"), &chunked(b)).unwrap();
        }
        assert_eq!(s.search("keyword", 3, Scope::All).unwrap().len(), 3);
        assert!(s.search("keyword", 0, Scope::All).unwrap().is_empty());
    }

    // ---- equations ----

    #[test]
    fn equation_is_found_by_symbol_in_any_spelling() {
        let s = store_with(&[(
            "a.pdf",
            vec![
                txt(1, "Liquid fraction:"),
                eq(1, r"\nabla \cdot (\alpha_{\mathrm{L}} \boldsymbol{u}) = 0"),
            ],
        )]);
        for q in ["alpha_L", r"$\alpha_{\mathrm{L}}$", "α_L"] {
            let hits = s.search(q, 5, Scope::Equations).unwrap();
            assert_eq!(hits.len(), 1, "query {q:?}");
            assert_eq!(hits[0].entry.kind, HitKind::Equation);
            assert!(hits[0].entry.text.contains(r"\alpha_{\mathrm{L}}"));
        }
    }

    #[test]
    fn equation_is_found_by_words_in_its_context_and_keeps_it() {
        let s = store_with(&[(
            "a.pdf",
            vec![
                txt(2, "The continuity equation for the liquid phase reads:"),
                eq(2, "x = 1"),
                txt(2, "where x is the fraction."),
            ],
        )]);
        let hits = s.search("continuity liquid", 5, Scope::Equations).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].entry.before.contains("continuity"));
        assert!(hits[0].entry.after.starts_with("where x"));
        assert_eq!(hits[0].entry.citation.page_start, 2);
    }

    #[test]
    fn scope_filters_kinds_and_all_fuses_both() {
        let s = store_with(&[(
            "a.pdf",
            vec![
                txt(1, "The density rho appears below:"),
                eq(1, r"\rho u = m"),
            ],
        )]);
        let kinds = |scope| -> Vec<HitKind> {
            s.search("rho", 10, scope)
                .unwrap()
                .iter()
                .map(|h| h.entry.kind)
                .collect()
        };
        assert_eq!(kinds(Scope::Chunks), vec![HitKind::Chunk]);
        assert_eq!(kinds(Scope::Equations), vec![HitKind::Equation]);
        let all = s.search("rho", 10, Scope::All).unwrap();
        assert!(all.iter().any(|h| h.entry.kind == HitKind::Chunk));
        assert!(all.iter().any(|h| h.entry.kind == HitKind::Equation));
        assert!(
            all.windows(2).all(|w| w[0].score >= w[1].score),
            "fused list must be sorted"
        );
    }

    // ---- replace / remove / manifest ----

    #[test]
    fn replacing_a_document_removes_its_old_content() {
        let mut s = store_with(&[("a.pdf", vec![txt(1, "apples are red"), eq(1, "a = b")])]);
        s.replace_document(
            &meta("a.pdf", "h2"),
            &chunked(&[txt(1, "oranges are orange")]),
        )
        .unwrap();
        assert!(s.search("apples", 5, Scope::All).unwrap().is_empty());
        assert!(s.search("a", 5, Scope::Equations).unwrap().is_empty());
        assert_eq!(s.search("oranges", 5, Scope::All).unwrap().len(), 1);
        assert_eq!(
            s.stats().unwrap(),
            Stats {
                documents: 1,
                chunks: 1,
                equations: 0
            }
        );
    }

    #[test]
    fn removing_a_document_deletes_everything_derived_from_it() {
        let mut s = store_with(&[
            ("a.pdf", vec![txt(1, "apples"), eq(1, r"\alpha = 1")]),
            ("b.pdf", vec![txt(1, "apples too")]),
        ]);
        assert!(s.remove_document(Path::new("a.pdf")).unwrap());
        let hits = s.search("apples", 10, Scope::All).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].entry.citation.doc_path, "b.pdf");
        assert!(s.search("alpha", 10, Scope::Equations).unwrap().is_empty());
        assert_eq!(
            s.stats().unwrap(),
            Stats {
                documents: 1,
                chunks: 1,
                equations: 0
            }
        );
        assert!(
            !s.remove_document(Path::new("a.pdf")).unwrap(),
            "second removal reports absence"
        );
    }

    #[test]
    fn manifest_reflects_stored_documents_and_drives_the_scan_plan() {
        let mut s = Store::open_in_memory().unwrap();
        s.replace_document(&meta("keep.pdf", "h1"), &chunked(&[txt(1, "x")]))
            .unwrap();
        s.replace_document(&meta("edit.pdf", "h2"), &chunked(&[txt(1, "y")]))
            .unwrap();
        s.replace_document(&meta("gone.pdf", "h3"), &chunked(&[txt(1, "z")]))
            .unwrap();
        let m = s.manifest().unwrap();
        assert_eq!(
            m.get(Path::new("keep.pdf")),
            Some(&CacheEntry {
                hash: "h1".into(),
                pipeline_version: 1
            })
        );
        let scanned = |p: &str, h: &str| ScannedFile {
            rel_path: p.into(),
            kind: SourceKind::Pdf,
            hash: h.into(),
            size: 1,
        };
        let p = plan(
            &[
                scanned("keep.pdf", "h1"),
                scanned("edit.pdf", "NEW"),
                scanned("add.pdf", "h9"),
            ],
            &m,
            1,
        );
        assert_eq!(p.unchanged, vec![PathBuf::from("keep.pdf")]);
        assert_eq!(p.changed.len(), 1);
        assert_eq!(p.new.len(), 1);
        assert_eq!(p.removed, vec![PathBuf::from("gone.pdf")]);
    }

    // ---- robustness ----

    #[test]
    fn hostile_and_empty_queries_never_error() {
        let s = store_with(&[("a.pdf", vec![txt(1, "plain words here"), eq(1, "x")])]);
        for q in [
            "",
            "   ",
            "\"",
            "AND OR NOT",
            "foo\"bar",
            "(",
            "NEAR(",
            "*",
            "\\",
            "a:b",
            "-x",
            "'; DROP TABLE chunks;--",
            &"z".repeat(5000),
        ] {
            assert!(s.search(q, 5, Scope::All).is_ok(), "query {q:?} errored");
        }
        assert!(s.search("", 5, Scope::All).unwrap().is_empty());
        assert_eq!(
            s.stats().unwrap().chunks,
            1,
            "injection attempt must not touch data"
        );
    }

    // ---- getters ----

    #[test]
    fn getters_return_entries_with_citations() {
        let s = store_with(&[(
            "a.pdf",
            vec![head("Model"), txt(2, "Intro line:"), eq(2, "u = 1")],
        )]);
        let ch = s.search("intro", 5, Scope::Chunks).unwrap()[0]
            .entry
            .clone();
        let got = s.chunk(ch.id).unwrap().unwrap();
        assert_eq!(got, ch);
        let e = s.search("intro", 5, Scope::Equations).unwrap()[0]
            .entry
            .clone();
        let got = s.equation(e.id).unwrap().unwrap();
        assert_eq!(got.text, "u = 1");
        assert_eq!(got.citation.section_path, vec!["Model"]);
        assert!(s.chunk(9999).unwrap().is_none());
        assert!(s.equation(9999).unwrap().is_none());
    }

    // ---- document listing ----

    #[test]
    fn documents_are_listed_with_counts_in_path_order() {
        let s = store_with(&[
            ("b.pdf", vec![txt(1, "one"), eq(1, "x")]),
            ("a.pdf", vec![head("H"), txt(3, "two"), txt(3, "three")]),
        ]);
        let docs = s.documents().unwrap();
        let paths: Vec<_> = docs.iter().map(|d| d.path.as_str()).collect();
        assert_eq!(paths, vec!["a.pdf", "b.pdf"]);
        let b = s.document("b.pdf").unwrap().unwrap();
        assert_eq!((b.chunks, b.equations, b.pages), (1, 1, 4));
        assert_eq!(b.kind, "pdf");
        assert_eq!(b.title.as_deref(), Some("Title of b.pdf"));
        assert!(s.document("missing.pdf").unwrap().is_none());
    }

    // ---- persistence ----

    #[test]
    fn data_persists_across_reopen() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kb.sqlite");
        {
            let mut s = Store::open(&path).unwrap();
            s.replace_document(
                &meta("a.pdf", "h"),
                &chunked(&[txt(1, "persistent words"), eq(1, r"\beta = 2")]),
            )
            .unwrap();
        }
        let s = Store::open(&path).unwrap();
        assert_eq!(
            texts(&s.search("persistent", 5, Scope::Chunks).unwrap()).len(),
            1
        );
        assert_eq!(s.search("beta", 5, Scope::Equations).unwrap().len(), 1);
        assert_eq!(s.manifest().unwrap().len(), 1);
    }
}
