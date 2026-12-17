//! SQLite store: documents, chunks, equations, full-text search with exact citations.
//!
//! One file holds everything. Search is BM25 over FTS5 tables that contain *pre-tokenized* text
//! (see `tokenize`), so LaTeX, plain words and unicode spellings of a symbol all match each other.
//! Every hit carries a `Citation` (document, page span, section path).

use crate::chunk::Chunked;
use crate::chunk::split_sentences;
use crate::figures::{Figure, FigureKind, figure_references};
use crate::fusion;
use crate::scan::{CacheEntry, Manifest, SourceKind};
use crate::tokenize::{tokenize_latex, tokenize_text};
use crate::vector::{self, VectorError, VectorIndex};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("vector error: {0}")]
    Vector(#[from] VectorError),
    #[error("no embedding of model {model:?} for chunk {chunk_id}")]
    NoEmbedding { chunk_id: i64, model: String },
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
    Figure,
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
    /// Chunks and equations (figures only with `Scope::Figures`).
    All,
    Chunks,
    Equations,
    Figures,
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
CREATE TABLE IF NOT EXISTS chunk_embeddings(
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL, PRIMARY KEY(chunk_id, model));
CREATE TABLE IF NOT EXISTS figures(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, number TEXT, label TEXT NOT NULL, caption TEXT NOT NULL, raw_caption TEXT NOT NULL,
  page INTEGER NOT NULL, section_path TEXT NOT NULL, bbox TEXT, panels TEXT NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS figures_doc ON figures(doc_id);
CREATE TABLE IF NOT EXISTS figure_refs(
  figure_id INTEGER NOT NULL REFERENCES figures(id) ON DELETE CASCADE,
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  panels TEXT NOT NULL, PRIMARY KEY(figure_id, chunk_id));
CREATE VIRTUAL TABLE IF NOT EXISTS figure_fts USING fts5(caption, discussion, tokenize = "unicode61 tokenchars '_.'");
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
    tx.execute(
        "DELETE FROM figure_fts WHERE rowid IN (SELECT id FROM figures WHERE doc_id = ?1)",
        [id],
    )?;
    tx.execute("DELETE FROM documents WHERE id = ?1", [id])?;
    Ok(true)
}

/// Text of a chunk as it is embedded: section path on its own line, then the text.
pub fn embedding_text(section_path: &[String], text: &str) -> String {
    if section_path.is_empty() {
        text.to_string()
    } else {
        format!("{}\n{}", section_path.join(" > "), text)
    }
}

/// A chunk that still needs an embedding for some model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedItem {
    pub id: i64,
    /// Exactly the text to embed (see `embedding_text`).
    pub text: String,
}

/// A chunk that discusses a figure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Citing {
    pub chunk_id: i64,
    /// Panel letters cited in that chunk ("a", "b"); empty when the figure is cited as a whole.
    pub panels: Vec<String>,
    /// The sentences of the chunk that mention the figure (the caption itself excluded).
    pub excerpt: String,
}

/// A stored figure with the paragraphs that cite it.
#[derive(Debug, Clone, PartialEq)]
pub struct FigureRecord {
    pub id: i64,
    pub citation: Citation,
    pub number: Option<String>,
    pub label: String,
    pub caption: String,
    pub bbox: Option<[f32; 4]>,
    pub panels: Vec<[f32; 4]>,
    pub kind: FigureKind,
    pub citing: Vec<Citing>,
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

fn kind_name(k: FigureKind) -> &'static str {
    match k {
        FigureKind::Image => "image",
        FigureKind::Chart => "chart",
        FigureKind::Mixed => "mixed",
    }
}

fn kind_from(s: &str) -> FigureKind {
    match s {
        "chart" => FigureKind::Chart,
        "mixed" => FigureKind::Mixed,
        _ => FigureKind::Image,
    }
}

/// The sentences of `chunk_text` that cite figure `number`, with the figure's own caption left out
/// (the caption is not the authors' discussion of it).
fn discussion_sentences(chunk_text: &str, raw_caption: &str, number: &str) -> Vec<String> {
    let text = if raw_caption.is_empty() {
        chunk_text.to_string()
    } else {
        chunk_text.replace(raw_caption, " ")
    };
    split_sentences(&text)
        .into_iter()
        .filter(|s| figure_references(s).iter().any(|r| r.number == number))
        .collect()
}

fn cited_panels(sentences: &[String], number: &str) -> Vec<String> {
    let mut panels: Vec<String> = sentences
        .iter()
        .flat_map(|s| figure_references(s))
        .filter(|r| r.number == number)
        .filter_map(|r| r.panel)
        .collect();
    panels.sort();
    panels.dedup();
    panels
}

fn insert_figures(
    tx: &Transaction,
    doc_id: i64,
    chunk_ids: &[i64],
    chunked: &Chunked,
    figures: &[Figure],
) -> Result<()> {
    for (idx, fig) in figures.iter().enumerate() {
        let section: Vec<String> = fig
            .caption_block
            .and_then(|cb| chunked.chunks.iter().find(|c| c.blocks.contains(&cb)))
            .map(|c| c.section_path.clone())
            .unwrap_or_default();
        tx.execute(
            "INSERT INTO figures(doc_id, idx, number, label, caption, raw_caption, page, section_path, bbox, panels, kind)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            params![
                doc_id,
                idx as i64,
                fig.number,
                fig.label,
                fig.caption,
                fig.raw_caption,
                fig.page,
                serde_json::to_string(&section)?,
                fig.bbox.map(|b| serde_json::to_string(&b)).transpose()?,
                serde_json::to_string(&fig.panels)?,
                kind_name(fig.kind)
            ],
        )?;
        let fig_id = tx.last_insert_rowid();
        let mut discussion: Vec<String> = Vec::new();
        if let Some(number) = &fig.number {
            for (ci, chunk) in chunked.chunks.iter().enumerate() {
                let sentences = discussion_sentences(&chunk.text, &fig.raw_caption, number);
                if sentences.is_empty() {
                    continue;
                }
                tx.execute(
                    "INSERT INTO figure_refs(figure_id, chunk_id, panels) VALUES (?1, ?2, ?3)",
                    params![
                        fig_id,
                        chunk_ids[ci],
                        serde_json::to_string(&cited_panels(&sentences, number))?
                    ],
                )?;
                discussion.extend(sentences);
            }
        }
        let discussion_text: String = discussion.join(" ").chars().take(6000).collect();
        tx.execute(
            "INSERT INTO figure_fts(rowid, caption, discussion) VALUES (?1, ?2, ?3)",
            params![
                fig_id,
                tokenize_text(&format!("{} {}", fig.label, fig.caption)).join(" "),
                tokenize_text(&discussion_text).join(" ")
            ],
        )?;
    }
    Ok(())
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
        self.replace_document_with_figures(meta, chunked, &[])
    }

    /// Like `replace_document`, also storing `figures` (from `figures::extract_figures` on the same
    /// blocks) and linking each to the chunks whose sentences cite it.
    pub fn replace_document_with_figures(
        &mut self,
        meta: &DocMeta,
        chunked: &Chunked,
        figures: &[Figure],
    ) -> Result<i64> {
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
        insert_figures(&tx, doc_id, &chunk_ids, chunked, figures)?;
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
        if scope == Scope::Figures {
            return self.search_figures(query, limit);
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

    /// Chunks that have no stored embedding for `model`, in id order.
    pub fn chunks_missing_embeddings(&self, model: &str) -> Result<Vec<EmbedItem>> {
        let mut st = self.conn.prepare(
            "SELECT c.id, c.text, c.section_path FROM chunks c
             LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.model = ?1
             WHERE e.chunk_id IS NULL ORDER BY c.id",
        )?;
        let rows = st.query_map([model], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, text, sp) = row?;
            let section: Vec<String> = serde_json::from_str(&sp)?;
            out.push(EmbedItem {
                id,
                text: embedding_text(&section, &text),
            });
        }
        Ok(out)
    }

    /// Store (or replace) embeddings. Vectors are normalized; all vectors of one model share a dimension.
    pub fn set_chunk_embeddings(&mut self, model: &str, items: &[(i64, Vec<f32>)]) -> Result<()> {
        let Some(first) = items.first() else {
            return Ok(());
        };
        let dim = first.1.len();
        for (_, v) in items {
            if v.is_empty() {
                return Err(VectorError::Empty.into());
            }
            if v.len() != dim {
                return Err(VectorError::Dim {
                    expected: dim,
                    got: v.len(),
                }
                .into());
            }
        }
        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT dim FROM chunk_embeddings WHERE model = ?1 LIMIT 1",
                [model],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(d) = existing
            && d as usize != dim
        {
            return Err(VectorError::Dim {
                expected: d as usize,
                got: dim,
            }
            .into());
        }
        let tx = self.conn.transaction()?;
        for (id, v) in items {
            let mut v = v.clone();
            vector::normalize(&mut v);
            tx.execute(
                "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, model, dim, vec) VALUES (?1, ?2, ?3, ?4)",
                params![id, model, dim as i64, vector::encode(&v)],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// (model, number of embedded chunks), ordered by model name.
    pub fn embedding_stats(&self) -> Result<Vec<(String, u64)>> {
        let mut st = self.conn.prepare(
            "SELECT model, count(*) FROM chunk_embeddings GROUP BY model ORDER BY model",
        )?;
        let rows = st.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn vector_index(&self, model: &str) -> Result<VectorIndex> {
        let mut st = self.conn.prepare(
            "SELECT chunk_id, dim, vec FROM chunk_embeddings WHERE model = ?1 ORDER BY chunk_id",
        )?;
        let rows = st.query_map([model], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut index: Option<VectorIndex> = None;
        for row in rows {
            let (id, dim, blob) = row?;
            let idx = index.get_or_insert_with(|| VectorIndex::new(dim as usize));
            idx.push(id, &vector::decode(&blob)?)?;
        }
        Ok(index.unwrap_or_else(|| VectorIndex::new(0)))
    }

    fn hits_from_scored(&self, scored: Vec<(i64, f64)>) -> Result<Vec<Hit>> {
        let mut hits = Vec::with_capacity(scored.len());
        for (id, score) in scored {
            if let Some(entry) = self.chunk(id)? {
                hits.push(Hit { entry, score });
            }
        }
        Ok(hits)
    }

    /// Chunks most similar to chunk `chunk_id` (cosine), excluding itself. Needs no model server.
    pub fn related(&self, chunk_id: i64, model: &str, k: usize) -> Result<Vec<Hit>> {
        let index = self.vector_index(model)?;
        let v = index.get(chunk_id).ok_or_else(|| StoreError::NoEmbedding {
            chunk_id,
            model: model.to_string(),
        })?;
        let scored = index
            .top_k(v, k + 1)?
            .into_iter()
            .filter(|(id, _)| *id != chunk_id)
            .take(k)
            .map(|(id, s)| (id, s as f64))
            .collect();
        self.hits_from_scored(scored)
    }

    pub fn search_dense(&self, qvec: &[f32], model: &str, k: usize) -> Result<Vec<Hit>> {
        let index = self.vector_index(model)?;
        if index.is_empty() {
            return Ok(Vec::new());
        }
        let scored = index
            .top_k(qvec, k)?
            .into_iter()
            .map(|(id, s)| (id, s as f64))
            .collect();
        self.hits_from_scored(scored)
    }

    /// Chunk search blending BM25 and embedding similarity by weighted reciprocal-rank fusion.
    /// With no stored embeddings for `model` it degrades to BM25 ranking.
    pub fn search_hybrid(
        &self,
        query: &str,
        qvec: &[f32],
        model: &str,
        limit: usize,
        bm25_weight: f64,
    ) -> Result<Vec<Hit>> {
        const DEPTH: usize = 50;
        let Some(expr) = match_expr(query) else {
            return Ok(Vec::new());
        };
        if limit == 0 {
            return Ok(Vec::new());
        }
        let bm25_ids: Vec<i64> = self
            .ranked(
                "SELECT rowid, bm25(chunk_fts) FROM chunk_fts WHERE chunk_fts MATCH ?1 ORDER BY bm25(chunk_fts) LIMIT ?2",
                &expr,
                DEPTH,
            )?
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let index = self.vector_index(model)?;
        let dense_ids: Vec<i64> = if index.is_empty() {
            Vec::new()
        } else {
            index
                .top_k(qvec, DEPTH)?
                .into_iter()
                .map(|(id, _)| id)
                .collect()
        };
        let fused = fusion::rrf(&[&bm25_ids, &dense_ids], &[bm25_weight, 1.0], DEPTH);
        self.hits_from_scored(fused.into_iter().take(limit).collect())
    }

    fn load_figure(&self, id: i64) -> Result<Option<FigureRecord>> {
        type Row = (
            Option<String>,
            String,
            String,
            String,
            u32,
            String,
            Option<String>,
            String,
            String,
            String,
            Option<String>,
        );
        let row: Option<Row> = self
            .conn
            .query_row(
                "SELECT f.number, f.label, f.caption, f.raw_caption, f.page, f.section_path, f.bbox, f.panels,
                        f.kind, d.path, d.title
                 FROM figures f JOIN documents d ON d.id = f.doc_id WHERE f.id = ?1",
                [id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                    ))
                },
            )
            .optional()?;
        let Some((
            number,
            label,
            caption,
            raw_caption,
            page,
            section,
            bbox,
            panels,
            kind,
            path,
            title,
        )) = row
        else {
            return Ok(None);
        };
        let mut citing = Vec::new();
        let mut st = self.conn.prepare(
            "SELECT r.chunk_id, r.panels, c.text FROM figure_refs r JOIN chunks c ON c.id = r.chunk_id
             WHERE r.figure_id = ?1 ORDER BY r.chunk_id",
        )?;
        let rows = st.query_map([id], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let (chunk_id, panels_json, text) = row?;
            let sentences = number
                .as_deref()
                .map(|n| discussion_sentences(&text, &raw_caption, n))
                .unwrap_or_default();
            citing.push(Citing {
                chunk_id,
                panels: serde_json::from_str(&panels_json)?,
                excerpt: sentences.join(" "),
            });
        }
        Ok(Some(FigureRecord {
            id,
            citation: Citation {
                doc_path: path,
                doc_title: title,
                page_start: page,
                page_end: page,
                section_path: serde_json::from_str(&section)?,
            },
            number,
            label,
            caption,
            bbox: bbox.map(|b| serde_json::from_str(&b)).transpose()?,
            panels: serde_json::from_str(&panels)?,
            kind: kind_from(&kind),
            citing,
        }))
    }

    pub fn figure(&self, id: i64) -> Result<Option<FigureRecord>> {
        self.load_figure(id)
    }

    /// The figures of one document in reading order.
    pub fn document_figures(&self, path: &str) -> Result<Vec<FigureRecord>> {
        let mut st = self.conn.prepare(
            "SELECT f.id FROM figures f JOIN documents d ON d.id = f.doc_id WHERE d.path = ?1 ORDER BY f.idx",
        )?;
        let ids = st
            .query_map([path], |r| r.get::<_, i64>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(f) = self.load_figure(id)? {
                out.push(f);
            }
        }
        Ok(out)
    }

    /// Figures ranked by BM25 over their caption (weight 3) and the paragraphs that discuss them.
    pub fn search_figures(&self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        let Some(expr) = match_expr(query) else {
            return Ok(Vec::new());
        };
        if limit == 0 {
            return Ok(Vec::new());
        }
        let rows = self.ranked(
            "SELECT rowid, bm25(figure_fts, 3.0, 1.0) FROM figure_fts WHERE figure_fts MATCH ?1
             ORDER BY bm25(figure_fts, 3.0, 1.0) LIMIT ?2",
            &expr,
            limit,
        )?;
        let mut hits = Vec::with_capacity(rows.len());
        for (id, score) in rows {
            if let Some(f) = self.load_figure(id)? {
                let excerpts: Vec<String> = f
                    .citing
                    .iter()
                    .filter(|c| !c.excerpt.is_empty())
                    .take(3)
                    .map(|c| c.excerpt.chars().take(300).collect())
                    .collect();
                hits.push(Hit {
                    entry: Entry {
                        kind: HitKind::Figure,
                        id,
                        citation: f.citation.clone(),
                        text: f.caption.clone(),
                        before: f.label.clone(),
                        after: excerpts.join(" … "),
                    },
                    score,
                });
            }
        }
        Ok(hits)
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

    // ---- embeddings, related passages, hybrid search ----

    fn three_chunks() -> Store {
        // three separate documents so each is its own chunk
        store_with(&[
            ("a.pdf", vec![txt(1, "cavitation inception in nozzles")]),
            (
                "b.pdf",
                vec![txt(2, "vapor pocket formation near the throat")],
            ),
            ("c.pdf", vec![txt(3, "dissolved carbon dioxide solubility")]),
        ])
    }
    fn chunk_ids(s: &Store) -> Vec<i64> {
        s.chunks_missing_embeddings("none-yet")
            .unwrap()
            .iter()
            .map(|i| i.id)
            .collect()
    }

    #[test]
    fn embedding_text_puts_the_section_on_its_own_line() {
        assert_eq!(
            embedding_text(&["Model".into(), "Setup".into()], "Body."),
            "Model > Setup\nBody."
        );
        assert_eq!(embedding_text(&[], "Body."), "Body.");
    }

    #[test]
    fn missing_embeddings_list_shrinks_per_model_independently() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        assert_eq!(ids.len(), 3);
        let all = s.chunks_missing_embeddings("m1").unwrap();
        assert_eq!(all[0].text, "cavitation inception in nozzles");
        s.set_chunk_embeddings("m1", &[(ids[0], vec![1.0, 0.0]), (ids[1], vec![0.0, 1.0])])
            .unwrap();
        let left: Vec<_> = s
            .chunks_missing_embeddings("m1")
            .unwrap()
            .iter()
            .map(|i| i.id)
            .collect();
        assert_eq!(left, vec![ids[2]]);
        assert_eq!(
            s.chunks_missing_embeddings("m2").unwrap().len(),
            3,
            "another model is independent"
        );
        assert_eq!(s.embedding_stats().unwrap(), vec![("m1".to_string(), 2)]);
    }

    #[test]
    fn embeddings_are_replaced_and_dimensions_validated() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        s.set_chunk_embeddings("m", &[(ids[0], vec![1.0, 0.0])])
            .unwrap();
        s.set_chunk_embeddings("m", &[(ids[0], vec![0.0, 1.0])])
            .unwrap();
        assert_eq!(s.embedding_stats().unwrap(), vec![("m".to_string(), 1)]);
        assert_eq!(
            s.vector_index("m").unwrap().get(ids[0]).unwrap(),
            &[0.0, 1.0]
        );
        // mixed dimensions in one call, and a different dimension than already stored for the model
        assert!(matches!(
            s.set_chunk_embeddings("m", &[(ids[1], vec![1.0, 0.0]), (ids[2], vec![1.0])]),
            Err(StoreError::Vector(_))
        ));
        assert!(matches!(
            s.set_chunk_embeddings("m", &[(ids[1], vec![1.0, 0.0, 0.0])]),
            Err(StoreError::Vector(_))
        ));
        assert_eq!(
            s.embedding_stats().unwrap(),
            vec![("m".to_string(), 1)],
            "failed calls store nothing"
        );
    }

    #[test]
    fn embeddings_disappear_with_their_document() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        s.set_chunk_embeddings("m", &[(ids[0], vec![1.0, 0.0])])
            .unwrap();
        s.replace_document(
            &meta("a.pdf", "h2"),
            &chunked(&[txt(1, "completely new text")]),
        )
        .unwrap();
        assert!(s.embedding_stats().unwrap().is_empty());
        assert_eq!(s.chunks_missing_embeddings("m").unwrap().len(), 3);
        s.remove_document(Path::new("b.pdf")).unwrap();
        assert_eq!(s.chunks_missing_embeddings("m").unwrap().len(), 2);
    }

    #[test]
    fn related_returns_similar_chunks_with_citations_and_excludes_itself() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        s.set_chunk_embeddings(
            "m",
            &[
                (ids[0], vec![1.0, 0.0]),
                (ids[1], vec![0.9, 0.1]),
                (ids[2], vec![0.0, 1.0]),
            ],
        )
        .unwrap();
        let rel = s.related(ids[0], "m", 5).unwrap();
        assert_eq!(rel.len(), 2, "itself excluded");
        assert_eq!(rel[0].entry.id, ids[1]);
        assert_eq!(rel[0].entry.citation.doc_path, "b.pdf");
        assert_eq!(rel[0].entry.kind, HitKind::Chunk);
        assert!(rel[0].score > rel[1].score && rel[0].score > 0.9);
        assert_eq!(s.related(ids[0], "m", 1).unwrap().len(), 1);
        assert!(matches!(
            s.related(ids[0], "other", 3),
            Err(StoreError::NoEmbedding { .. })
        ));
        assert!(matches!(
            s.related(9999, "m", 3),
            Err(StoreError::NoEmbedding { .. })
        ));
    }

    #[test]
    fn dense_search_finds_the_nearest_chunk_without_any_shared_word() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        s.set_chunk_embeddings(
            "m",
            &[
                (ids[0], vec![1.0, 0.0]),
                (ids[1], vec![0.0, 1.0]),
                (ids[2], vec![-1.0, 0.0]),
            ],
        )
        .unwrap();
        let hits = s.search_dense(&[0.1, 1.0], "m", 2).unwrap();
        assert_eq!(hits[0].entry.id, ids[1]);
        assert_eq!(hits.len(), 2);
        assert!(
            s.search_dense(&[1.0, 0.0, 0.0], "m", 2).is_err(),
            "wrong dimension"
        );
        assert!(
            s.search_dense(&[1.0, 0.0], "unembedded-model", 2)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn hybrid_blends_keyword_and_vector_rankings() {
        let mut s = three_chunks();
        let ids = chunk_ids(&s);
        // chunk 0 matches the query words; chunk 1 is the vector neighbour of the query; chunk 2 is neither
        s.set_chunk_embeddings(
            "m",
            &[
                (ids[0], vec![0.0, 1.0]),
                (ids[1], vec![1.0, 0.0]),
                (ids[2], vec![-1.0, 0.0]),
            ],
        )
        .unwrap();
        let q = [1.0, 0.0];
        let keyword_heavy = s.search_hybrid("cavitation", &q, "m", 3, 3.0).unwrap();
        assert_eq!(
            keyword_heavy[0].entry.id, ids[0],
            "strong keyword match stays first at weight 3"
        );
        assert!(
            keyword_heavy.iter().any(|h| h.entry.id == ids[1]),
            "vector neighbour is brought in"
        );
        let vector_only = s.search_hybrid("cavitation", &q, "m", 3, 0.0).unwrap();
        assert_eq!(
            vector_only[0].entry.id, ids[1],
            "with no keyword weight the vector neighbour wins"
        );
        assert!(keyword_heavy.windows(2).all(|w| w[0].score >= w[1].score));
        assert_eq!(
            s.search_hybrid("cavitation", &q, "m", 1, 3.0)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn hybrid_without_embeddings_is_plain_keyword_search() {
        let s = three_chunks();
        let hits = s
            .search_hybrid("cavitation", &[1.0, 0.0], "m", 5, 3.0)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].entry.citation.doc_path, "a.pdf");
        assert!(
            s.search_hybrid("", &[1.0, 0.0], "m", 5, 3.0)
                .unwrap()
                .is_empty()
        );
    }

    // ---- figures ----

    use crate::figures::extract_figures;

    fn image_block(page: u32, bbox: [f32; 4]) -> Block {
        Block {
            kind: BlockKind::Figure,
            page,
            content: String::new(),
            latex: None,
            bbox: Some(bbox),
        }
    }
    fn caption_block(page: u32, s: &str) -> Block {
        blk(BlockKind::Caption, page, s)
    }

    /// One document: a paragraph citing Fig. 2a, the figure with its caption, another paragraph citing Fig. 2b.
    fn fig_store() -> (Store, i64) {
        let blocks = vec![
            head("Results"),
            txt(2, "The pressure drops sharply at the inlet, see Fig. 2a."),
            image_block(2, [10.0, 20.0, 110.0, 80.0]),
            caption_block(2, "Fig. 2. Pressure along the wall: (a) near wall."),
            txt(2, "Fig. 2b shows the centerline recovery."),
        ];
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .replace_document_with_figures(
                &meta("p.pdf", "h"),
                &chunked(&blocks),
                &extract_figures(&blocks),
            )
            .unwrap();
        assert!(id > 0);
        let fig_id = s.search_figures("pressure", 1).unwrap()[0].entry.id;
        (s, fig_id)
    }

    #[test]
    fn a_figure_is_stored_with_its_caption_geometry_section_and_citing_paragraphs() {
        let (s, id) = fig_store();
        let f = s.figure(id).unwrap().unwrap();
        assert_eq!(
            (f.number.as_deref(), f.label.as_str()),
            (Some("2"), "Fig. 2")
        );
        assert_eq!(f.caption, "Pressure along the wall: (a) near wall.");
        assert_eq!(
            (f.citation.page_start, f.citation.doc_path.as_str()),
            (2, "p.pdf")
        );
        assert_eq!(f.citation.section_path, vec!["Results"]);
        assert_eq!(f.kind, FigureKind::Image);
        assert_eq!(f.bbox, Some([10.0, 20.0, 110.0, 80.0]));
        assert_eq!(
            f.citing.len(),
            1,
            "one chunk holds both the discussion and the caption"
        );
        assert_eq!(f.citing[0].panels, vec!["a", "b"]);
        assert!(
            f.citing[0].excerpt.contains("pressure drops sharply")
                && f.citing[0].excerpt.contains("centerline recovery")
        );
        assert!(
            !f.citing[0].excerpt.contains("near wall"),
            "the caption itself is not 'discussion': {:?}",
            f.citing[0].excerpt
        );
    }

    #[test]
    fn figures_are_searchable_by_caption_words_and_by_the_discussion() {
        let (s, id) = fig_store();
        for q in ["near wall", "pressure drops sharply", "centerline recovery"] {
            let hits = s.search_figures(q, 5).unwrap();
            assert_eq!(hits.len(), 1, "query {q:?}");
            assert_eq!(
                (hits[0].entry.id, hits[0].entry.kind),
                (id, HitKind::Figure)
            );
        }
        assert!(s.search_figures("turbulence", 5).unwrap().is_empty());
        let via_scope = s.search("near wall", 5, Scope::Figures).unwrap();
        assert_eq!(via_scope[0].entry.id, id);
        assert!(
            s.search("near wall", 5, Scope::All)
                .unwrap()
                .iter()
                .all(|h| h.entry.kind != HitKind::Figure),
            "All stays chunks + equations"
        );
    }

    #[test]
    fn a_figure_hit_carries_its_label_caption_page_and_discussion() {
        let (s, _) = fig_store();
        let h = &s.search_figures("pressure", 3).unwrap()[0];
        assert_eq!(h.entry.before, "Fig. 2");
        assert_eq!(h.entry.text, "Pressure along the wall: (a) near wall.");
        assert!(
            h.entry.after.contains("pressure drops sharply"),
            "{:?}",
            h.entry.after
        );
        assert_eq!(h.entry.citation.page_start, 2);
        assert!(h.score > 0.0);
    }

    #[test]
    fn figures_are_replaced_and_removed_with_their_document() {
        let (mut s, id) = fig_store();
        let blocks = vec![txt(1, "nothing about figures")];
        s.replace_document_with_figures(&meta("p.pdf", "h2"), &chunked(&blocks), &[])
            .unwrap();
        assert!(s.figure(id).unwrap().is_none());
        assert!(s.search_figures("pressure", 5).unwrap().is_empty());
        let (mut s2, _) = fig_store();
        assert!(s2.remove_document(Path::new("p.pdf")).unwrap());
        assert!(s2.search_figures("pressure", 5).unwrap().is_empty());
        assert!(s2.document_figures("p.pdf").unwrap().is_empty());
    }

    #[test]
    fn uncaptioned_figures_are_stored_without_citations() {
        let blocks = vec![
            txt(1, "See Fig. 9 for details."),
            image_block(1, [0.0, 0.0, 5.0, 5.0]),
        ];
        let mut s = Store::open_in_memory().unwrap();
        s.replace_document_with_figures(
            &meta("q.pdf", "h"),
            &chunked(&blocks),
            &extract_figures(&blocks),
        )
        .unwrap();
        let figs = s.document_figures("q.pdf").unwrap();
        assert_eq!(figs.len(), 1);
        assert_eq!(
            (
                figs[0].number.clone(),
                figs[0].label.as_str(),
                figs[0].caption.as_str()
            ),
            (None, "", "")
        );
        assert!(figs[0].citing.is_empty());
    }

    #[test]
    fn document_figures_come_back_in_reading_order_with_separate_citations() {
        let blocks = vec![
            head("A"),
            txt(1, "Setup is in Fig. 1."),
            image_block(1, [0.0, 0.0, 9.0, 9.0]),
            caption_block(1, "Fig. 1. The apparatus."),
            head("B"),
            txt(3, "Results are in Fig. 2 and Fig. 1 again."),
            image_block(3, [0.0, 0.0, 9.0, 9.0]),
            caption_block(3, "Fig. 2. The curves."),
        ];
        let mut s = Store::open_in_memory().unwrap();
        s.replace_document_with_figures(
            &meta("r.pdf", "h"),
            &chunked(&blocks),
            &extract_figures(&blocks),
        )
        .unwrap();
        let figs = s.document_figures("r.pdf").unwrap();
        assert_eq!(
            figs.iter().map(|f| f.label.as_str()).collect::<Vec<_>>(),
            vec!["Fig. 1", "Fig. 2"]
        );
        assert_eq!(
            figs[0].citing.len(),
            2,
            "Fig. 1 is discussed in section A and again in section B"
        );
        assert_eq!(figs[1].citing.len(), 1);
        assert_eq!(figs[1].citation.section_path, vec!["B"]);
        assert!(s.document_figures("missing.pdf").unwrap().is_empty());
    }

    #[test]
    fn plain_replace_document_stores_no_figures() {
        let mut s = Store::open_in_memory().unwrap();
        s.replace_document(&meta("p.pdf", "h"), &chunked(&[txt(1, "See Fig. 1.")]))
            .unwrap();
        assert!(s.document_figures("p.pdf").unwrap().is_empty());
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
