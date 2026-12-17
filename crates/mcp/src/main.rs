//! `razorkb-mcp`: serve the knowledge base to AI agents over MCP (stdio, newline-delimited JSON-RPC).
//!
//! Register with Claude Code:  claude mcp add razorkb -- razorkb-mcp --db /path/to/.razorkb/kb.sqlite
//! Stdout carries only protocol messages; all diagnostics go to stderr.

use anyhow::{Context, Result, bail};
use clap::Parser;
use razorkb::ModelArgs;
use razorkb_core::embed::Embedder;
use razorkb_core::rerank::Reranker;
use razorkb_core::store::Store;
use razorkb_mcp::{Context as McpContext, handle_with};
use std::io::{BufRead, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "razorkb-mcp",
    version,
    about = "MCP server for a RazorKB knowledge base (stdio)"
)]
struct Args {
    /// Knowledge base file created by `razorkb ingest`
    #[arg(long, env = "RAZORKB_DB", default_value = ".razorkb/kb.sqlite")]
    db: PathBuf,
    /// Optional model servers: enable `search` with `deep: true`. `related` works without them.
    #[command(flatten)]
    models: ModelArgs,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !args.db.exists() {
        bail!(
            "no knowledge base at {}; run `razorkb ingest <folder>` first",
            args.db.display()
        );
    }
    let store = Store::open(&args.db).with_context(|| format!("opening {}", args.db.display()))?;

    let embedder = args.models.embedder();
    let reranker = args.models.reranker();
    let ctx = McpContext {
        store: &store,
        embedder: embedder.as_ref().map(|e| e as &dyn Embedder),
        reranker: reranker.as_ref().map(|r| r as &dyn Reranker),
        embed_model: args.models.embed_model.clone(),
    };

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.context("reading stdin")?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_with(&ctx, &line) {
            writeln!(out, "{response}")?;
            out.flush()?;
        }
    }
    Ok(())
}
