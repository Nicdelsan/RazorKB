//! Runs the parser + chunker over real MiniCPM-OCR output when it is available locally.
//! `bench/parsed/` is gitignored (it contains the user's papers), so on a fresh checkout this test
//! skips itself. Run with `-- --nocapture` to see the statistics.

use razorkb_core::chunk::{BlockKind, ChunkConfig, chunk_blocks, estimate_tokens};
use razorkb_core::parse::from_sdk_json;
use std::path::PathBuf;

fn parsed_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/parsed/minicpm-ocr-1.0")
}

#[test]
fn real_documents_parse_and_chunk_consistently() {
    let dir = parsed_dir();
    let Ok(read) = std::fs::read_dir(&dir) else {
        eprintln!("skipped: {} not present", dir.display());
        return;
    };
    let cfg = ChunkConfig::default();
    let mut files = 0;
    for entry in read
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
    {
        let json = std::fs::read_to_string(entry.path()).unwrap();
        let doc =
            from_sdk_json(&json).unwrap_or_else(|e| panic!("{}: {e}", entry.path().display()));

        // independent count straight from the raw JSON
        let raw: serde_json::Value = serde_json::from_str(&json).unwrap();
        let expected_eq: usize = raw["pages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|p| p["ocr"]["blocks"].as_array().cloned().unwrap_or_default())
            .filter(|b| {
                b["label"] == "display_formula"
                    && !b["content"].as_str().unwrap_or("").trim().is_empty()
            })
            .count();

        let c = chunk_blocks(&doc.blocks, &cfg);
        let eq_blocks = doc
            .blocks
            .iter()
            .filter(|b| b.kind == BlockKind::Equation)
            .count();
        assert_eq!(
            eq_blocks,
            expected_eq,
            "{}: equation blocks",
            entry.path().display()
        );
        assert_eq!(
            c.equations.len(),
            expected_eq,
            "{}: equation records",
            entry.path().display()
        );
        assert!(!c.chunks.is_empty());
        assert!(c.chunks.iter().all(|ch| !ch.text.trim().is_empty()));
        assert!(
            c.chunks
                .iter()
                .all(|ch| ch.page_start >= 1 && ch.page_end >= ch.page_start)
        );
        for e in &c.equations {
            assert!(
                c.chunks[e.chunk_index]
                    .text
                    .contains(&format!("$${}$$", e.latex))
            );
        }
        let max = c
            .chunks
            .iter()
            .map(|ch| estimate_tokens(&ch.text))
            .max()
            .unwrap();
        let mean = c
            .chunks
            .iter()
            .map(|ch| estimate_tokens(&ch.text))
            .sum::<usize>()
            / c.chunks.len();
        let refs = doc
            .blocks
            .iter()
            .filter(|b| b.kind == BlockKind::Reference)
            .count();
        eprintln!(
            "{:<42} blocks {:4}  chunks {:3} (mean {:3} tok, max {:4})  equations {:3}  refs skipped {:3}  title {:?}",
            entry
                .file_name()
                .to_string_lossy()
                .chars()
                .take(40)
                .collect::<String>(),
            doc.blocks.len(),
            c.chunks.len(),
            mean,
            max,
            c.equations.len(),
            refs,
            doc.title
                .as_deref()
                .map(|t| t.chars().take(30).collect::<String>()),
        );
        files += 1;
    }
    eprintln!("checked {files} real documents");
}
