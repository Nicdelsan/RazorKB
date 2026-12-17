use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use razorkb::{ModelArgs, Ref, hit_to_json, parse_ref, render_entry, render_figure, render_hits};
use razorkb_core::deep::{DeepOptions, deep_search};
use razorkb_core::ingest::{
    CommandPdfParser, Event, IngestConfig, IngestError, JsonDirPdfParser, PdfParser, embed_missing,
    ingest_folder,
};
use razorkb_core::parse::ParsedDoc;
use razorkb_core::rerank::Reranker;
use razorkb_core::store::{Scope, Store};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "razorkb",
    version,
    about = "Fast, citation-exact knowledge base for scientific PDFs and notes"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Digest a folder of PDFs and notes (.md/.txt) into the knowledge base. Unchanged files are skipped.
    Ingest {
        folder: PathBuf,
        /// Database file [default: <folder>/.razorkb/kb.sqlite]
        #[arg(long, env = "RAZORKB_DB")]
        db: Option<PathBuf>,
        /// Folder of precomputed MiniCPM-OCR SDK JSON, one `<pdf stem>.json` per PDF
        #[arg(long)]
        parsed_dir: Option<PathBuf>,
        /// External OCR program run per PDF; `{input}` and `{output}` in --ocr-arg are replaced
        #[arg(long)]
        ocr_cmd: Option<PathBuf>,
        #[arg(long = "ocr-arg", allow_hyphen_values = true)]
        ocr_args: Vec<String>,
        /// Run the MiniCPM-OCR SDK (`minicpmvocr`) against a local llama.cpp server
        #[arg(long)]
        ocr_minicpm: bool,
        #[arg(long, default_value = "http://127.0.0.1:18499")]
        ocr_url: String,
        #[command(flatten)]
        models: ModelArgs,
    },
    /// Embed every chunk that has no vector yet (backfill, or after switching --embed-model)
    Embed {
        #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
        db: PathBuf,
        #[command(flatten)]
        models: ModelArgs,
    },
    /// Search chunks and equations (BM25, LaTeX-aware). Every result is cited with paper, page and section.
    Search {
        query: String,
        #[arg(short = 'k', long, default_value_t = 10)]
        limit: usize,
        /// Only equations
        #[arg(long, conflicts_with_all = ["chunks", "figures"])]
        equations: bool,
        /// Only text chunks
        #[arg(long, conflicts_with = "figures")]
        chunks: bool,
        /// Only figures: matches the caption and the paragraphs that discuss each figure
        #[arg(long, conflicts_with = "deep")]
        figures: bool,
        /// Deeper search over text chunks: embedding-hybrid candidates, then the reranker when --rerank-url is set
        #[arg(long)]
        deep: bool,
        /// Machine-readable output
        #[arg(long)]
        json: bool,
        #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
        db: PathBuf,
        #[command(flatten)]
        models: ModelArgs,
    },
    /// Passages similar to a chunk (cosine similarity of stored embeddings; needs no model server)
    Related {
        /// A chunk reference such as c12
        reference: String,
        #[arg(short = 'k', long, default_value_t = 5)]
        limit: usize,
        #[arg(long, env = "RAZORKB_EMBED_MODEL", default_value = "embeddinggemma-2")]
        embed_model: String,
        #[arg(long)]
        json: bool,
        #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
        db: PathBuf,
    },
    /// Show one result in full by its reference (c12 = chunk, e5 = equation)
    Show {
        reference: String,
        #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
        db: PathBuf,
    },
    /// Counts of stored documents, chunks, equations and embeddings
    Stats {
        #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
        db: PathBuf,
    },
}

struct NoPdfParser;

impl PdfParser for NoPdfParser {
    fn parse_pdf(&self, _path: &Path) -> Result<ParsedDoc, IngestError> {
        Err(IngestError::Parser(
            "no PDF parser configured: use --parsed-dir <folder of SDK JSON>, --ocr-cmd <program> [--ocr-arg ...], \
             or --ocr-minicpm"
                .into(),
        ))
    }
}

fn open_existing(db: &Path) -> Result<Store> {
    if !db.exists() {
        bail!(
            "no knowledge base at {}; run `razorkb ingest <folder>` first",
            db.display()
        );
    }
    Store::open(db).with_context(|| format!("opening {}", db.display()))
}

#[allow(clippy::too_many_arguments)]
fn ingest(
    folder: PathBuf,
    db: Option<PathBuf>,
    parsed_dir: Option<PathBuf>,
    ocr_cmd: Option<PathBuf>,
    ocr_args: Vec<String>,
    ocr_minicpm: bool,
    ocr_url: String,
    models: ModelArgs,
) -> Result<()> {
    if !folder.is_dir() {
        bail!("not a directory: {}", folder.display());
    }
    let db = db.unwrap_or_else(|| folder.join(".razorkb/kb.sqlite"));
    if let Some(parent) = db.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut store = Store::open(&db).with_context(|| format!("opening {}", db.display()))?;

    let parser: Box<dyn PdfParser> = if let Some(dir) = parsed_dir {
        Box::new(JsonDirPdfParser { dir })
    } else if let Some(program) = ocr_cmd {
        Box::new(CommandPdfParser {
            program,
            args: ocr_args,
        })
    } else if ocr_minicpm {
        Box::new(CommandPdfParser {
            program: "minicpmvocr".into(),
            args: [
                "parse",
                "{input}",
                "--device",
                "cpu",
                "--backend",
                "llamacpp",
                "--server-url",
                &ocr_url,
                "--model",
                "minicpm-ocr",
                "--json",
                "{output}",
                "-o",
                "/dev/null",
            ]
            .map(String::from)
            .to_vec(),
        })
    } else {
        Box::new(NoPdfParser)
    };

    let embedder = models.embedder();
    let mut total = 0usize;
    let mut done = 0usize;
    let report = ingest_folder(
        &mut store,
        &folder,
        parser.as_ref(),
        &IngestConfig::default(),
        embedder
            .as_ref()
            .map(|e| e as &dyn razorkb_core::embed::Embedder),
        &mut |e| match e {
            Event::Start { to_process } => total = to_process,
            Event::Embedding { done, total } => eprintln!("[embedding {done}/{total}]"),
            Event::Processed { path, ok } => {
                done += 1;
                eprintln!(
                    "[{done}/{total}] {} {}",
                    if ok { "ok    " } else { "FAILED" },
                    path.display()
                );
            }
        },
    )?;
    println!(
        "added {}, updated {}, unchanged {}, removed {}, failed {}",
        report.added,
        report.updated,
        report.unchanged,
        report.removed,
        report.failed.len()
    );
    if report.figures > 0 {
        println!(
            "{} figure{} found",
            report.figures,
            if report.figures == 1 { "" } else { "s" }
        );
    }
    for (path, why) in &report.failed {
        println!("failed: {}: {why}", path.display());
    }
    if embedder.is_some() {
        println!(
            "embedded {} chunks (model {})",
            report.embedded, models.embed_model
        );
        if let Some(why) = &report.embed_error {
            println!(
                "embedding failed: {why} (documents are stored; run `razorkb embed` to retry)"
            );
        }
    }
    println!("database: {}", db.display());
    Ok(())
}

fn print_hits(hits: &[razorkb_core::store::Hit], json: bool) -> Result<()> {
    if json {
        let v: Vec<_> = hits.iter().map(hit_to_json).collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        print!("{}", render_hits(hits));
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Ingest {
            folder,
            db,
            parsed_dir,
            ocr_cmd,
            ocr_args,
            ocr_minicpm,
            ocr_url,
            models,
        } => ingest(
            folder,
            db,
            parsed_dir,
            ocr_cmd,
            ocr_args,
            ocr_minicpm,
            ocr_url,
            models,
        ),
        Cmd::Embed { db, models } => {
            let Some(embedder) = models.embedder() else {
                bail!("`razorkb embed` needs --embed-url (or RAZORKB_EMBED_URL)");
            };
            let mut store = open_existing(&db)?;
            let n = embed_missing(&mut store, &embedder, &mut |done, total| {
                eprintln!("[embedding {done}/{total}]")
            })?;
            println!("embedded {n} chunks (model {})", models.embed_model);
            Ok(())
        }
        Cmd::Search {
            query,
            limit,
            equations,
            chunks,
            figures,
            deep,
            json,
            db,
            models,
        } => {
            let store = open_existing(&db)?;
            let hits = if deep {
                if equations {
                    bail!("--deep searches text chunks only; drop --equations");
                }
                let Some(embedder) = models.embedder() else {
                    bail!("--deep needs --embed-url (and optionally --rerank-url)");
                };
                let reranker = models.reranker();
                match deep_search(
                    &store,
                    &embedder,
                    reranker.as_ref().map(|r| r as &dyn Reranker),
                    &query,
                    limit,
                    &DeepOptions::default(),
                ) {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!(
                            "warning: deep search failed ({e}); falling back to keyword search"
                        );
                        store.search(&query, limit, Scope::Chunks)?
                    }
                }
            } else {
                let scope = match (equations, chunks, figures) {
                    (true, _, _) => Scope::Equations,
                    (_, true, _) => Scope::Chunks,
                    (_, _, true) => Scope::Figures,
                    _ => Scope::All,
                };
                store.search(&query, limit, scope)?
            };
            print_hits(&hits, json)
        }
        Cmd::Related {
            reference,
            limit,
            embed_model,
            json,
            db,
        } => {
            let store = open_existing(&db)?;
            let id = match parse_ref(&reference).map_err(anyhow::Error::msg)? {
                Ref::Chunk(id) => id,
                Ref::Equation(_) | Ref::Figure(_) => {
                    bail!("only chunks have embeddings; give a chunk reference such as c12")
                }
            };
            let hits = match store.related(id, &embed_model, limit) {
                Ok(h) => h,
                Err(razorkb_core::store::StoreError::NoEmbedding { .. }) => {
                    if store.chunk(id)?.is_none() {
                        bail!("{reference} not found");
                    }
                    bail!(
                        "no embedding of model {embed_model:?} for {reference}; \
                         run `razorkb embed --embed-url <server> --embed-model {embed_model}` first"
                    )
                }
                Err(e) => return Err(e.into()),
            };
            if !json {
                println!("related to {reference}:");
            }
            print_hits(&hits, json)
        }
        Cmd::Show { reference, db } => {
            let store = open_existing(&db)?;
            let shown = match parse_ref(&reference).map_err(anyhow::Error::msg)? {
                Ref::Chunk(id) => store.chunk(id)?.map(|e| render_entry(&e)),
                Ref::Equation(id) => store.equation(id)?.map(|e| render_entry(&e)),
                Ref::Figure(id) => store.figure(id)?.map(|f| render_figure(&f)),
            };
            match shown {
                Some(text) => {
                    print!("{text}");
                    Ok(())
                }
                None => bail!("{reference} not found"),
            }
        }
        Cmd::Stats { db } => {
            let store = open_existing(&db)?;
            let s = store.stats()?;
            println!(
                "documents: {}\nchunks: {}\nequations: {}",
                s.documents, s.chunks, s.equations
            );
            let emb = store.embedding_stats()?;
            if emb.is_empty() {
                println!("embeddings: none");
            } else {
                let parts: Vec<String> = emb.iter().map(|(m, n)| format!("{m}={n}")).collect();
                println!("embeddings: {}", parts.join(", "));
            }
            Ok(())
        }
    }
}
