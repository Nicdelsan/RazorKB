use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use razorkb::{Ref, hit_to_json, parse_ref, render_entry, render_hits};
use razorkb_core::ingest::{
    CommandPdfParser, Event, IngestConfig, IngestError, JsonDirPdfParser, PdfParser, ingest_folder,
};
use razorkb_core::parse::ParsedDoc;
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
    },
    /// Search chunks and equations (BM25, LaTeX-aware). Every result is cited with paper, page and section.
    Search {
        query: String,
        #[arg(short = 'k', long, default_value_t = 10)]
        limit: usize,
        /// Only equations
        #[arg(long, conflicts_with = "chunks")]
        equations: bool,
        /// Only text chunks
        #[arg(long)]
        chunks: bool,
        /// Machine-readable output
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
    /// Counts of stored documents, chunks and equations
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

    let mut total = 0usize;
    let mut done = 0usize;
    let report = ingest_folder(
        &mut store,
        &folder,
        parser.as_ref(),
        &IngestConfig::default(),
        None,
        &mut |e| match e {
            Event::Start { to_process } => total = to_process,
            Event::Embedding { .. } => {}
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
    for (path, why) in &report.failed {
        println!("failed: {}: {why}", path.display());
    }
    println!("database: {}", db.display());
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
        } => ingest(
            folder,
            db,
            parsed_dir,
            ocr_cmd,
            ocr_args,
            ocr_minicpm,
            ocr_url,
        ),
        Cmd::Search {
            query,
            limit,
            equations,
            chunks,
            json,
            db,
        } => {
            let store = open_existing(&db)?;
            let scope = match (equations, chunks) {
                (true, _) => Scope::Equations,
                (_, true) => Scope::Chunks,
                _ => Scope::All,
            };
            let hits = store.search(&query, limit, scope)?;
            if json {
                let v: Vec<_> = hits.iter().map(hit_to_json).collect();
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                print!("{}", render_hits(&hits));
            }
            Ok(())
        }
        Cmd::Show { reference, db } => {
            let store = open_existing(&db)?;
            let entry = match parse_ref(&reference).map_err(anyhow::Error::msg)? {
                Ref::Chunk(id) => store.chunk(id)?,
                Ref::Equation(id) => store.equation(id)?,
            };
            match entry {
                Some(e) => {
                    print!("{}", render_entry(&e));
                    Ok(())
                }
                None => bail!("{reference} not found"),
            }
        }
        Cmd::Stats { db } => {
            let s = open_existing(&db)?.stats()?;
            println!(
                "documents: {}\nchunks: {}\nequations: {}",
                s.documents, s.chunks, s.equations
            );
            Ok(())
        }
    }
}
