//! Turn parser output into the chunker's `Block`s.
//!
//! - `from_sdk_json`: the MiniCPM-OCR SDK `--json` output (pages -> layout blocks with a label, a
//!   bounding box and recognised content).
//! - `from_markdown`: personal notes (`.md` / `.txt`).
//!
//! Layout labels are mapped as follows: running headers/footers/page numbers/equation numbers are
//! dropped; `doc_title` sets the document title and stays as text; `paragraph_title` becomes a
//! heading (level from numbering like "2.1");
//! `display_formula` becomes an equation; tables become plain text with cell separators; images and
//! charts become empty `Figure` blocks (kept for provenance, their content is not trusted as text);
//! bibliography entries become `Reference`; anything else with content is treated as text.

use crate::chunk::{Block, BlockKind};

#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unexpected document shape: {0}")]
    Shape(String),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedDoc {
    /// Document title when one was detected.
    pub title: Option<String>,
    /// Blocks in reading order; `page` is 1-based.
    pub blocks: Vec<Block>,
}

/// Heading level from numbering: "2 Method" -> 2, "2.1 Setup" -> 3, "3.2.1 x" -> 4, unnumbered -> 2.
pub fn heading_level(title: &str) -> u8 {
    let c: Vec<char> = title.trim().chars().collect();
    let (mut i, mut n) = (0usize, 0u8);
    loop {
        let start = i;
        while c.get(i).is_some_and(char::is_ascii_digit) {
            i += 1;
        }
        if i == start {
            break;
        }
        n += 1;
        if c.get(i) == Some(&'.') && c.get(i + 1).is_some_and(char::is_ascii_digit) {
            i += 1;
        } else {
            break;
        }
    }
    if c.get(i) == Some(&'.') {
        i += 1;
    }
    let numbered = n > 0 && c.get(i).is_none_or(|ch| ch.is_whitespace());
    if numbered { (1 + n).min(6) } else { 2 }
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// Strip HTML table markup: cells separated by " | ", rows by newlines.
pub fn table_to_text(html: &str) -> String {
    let mut rows: Vec<Vec<String>> = vec![vec![String::new()]];
    let mut chars = html.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '<' {
            rows.last_mut().and_then(|r| r.last_mut()).unwrap().push(ch);
            continue;
        }
        let mut tag = String::new();
        for t in chars.by_ref() {
            if t == '>' {
                break;
            }
            tag.push(t);
        }
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_lowercase();
        let closing = tag.starts_with('/');
        match (name.as_str(), closing) {
            ("tr", false) => rows.push(vec![String::new()]),
            ("td" | "th", false) => rows.last_mut().unwrap().push(String::new()),
            _ => {}
        }
    }
    rows.iter()
        .map(|r| {
            r.iter()
                .map(|c| {
                    decode_entities(c)
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|c| !c.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .filter(|r| !r.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(serde::Deserialize)]
struct RawDoc {
    pages: Option<Vec<RawPage>>,
}
#[derive(serde::Deserialize)]
struct RawPage {
    metadata: Option<RawMeta>,
    ocr: Option<RawOcr>,
}
#[derive(serde::Deserialize)]
struct RawMeta {
    page_index: Option<u32>,
}
#[derive(serde::Deserialize)]
struct RawOcr {
    blocks: Option<Vec<RawBlock>>,
}
#[derive(serde::Deserialize)]
struct RawBlock {
    order: Option<i64>,
    label: Option<String>,
    bbox: Option<Vec<f32>>,
    content: Option<String>,
}

const DROPPED: &[&str] = &[
    "header",
    "footer",
    "number",
    "formula_number",
    "header_image",
    "vision_footnote",
];

fn block(
    kind: BlockKind,
    page: u32,
    content: String,
    latex: Option<String>,
    bbox: Option<[f32; 4]>,
) -> Block {
    Block {
        kind,
        page,
        content,
        latex,
        bbox,
    }
}

pub fn from_sdk_json(json: &str) -> Result<ParsedDoc, ParseError> {
    let raw: RawDoc = serde_json::from_str(json)?;
    let pages = raw
        .pages
        .ok_or_else(|| ParseError::Shape("missing `pages`".into()))?;
    let mut keyed: Vec<(u32, i64, usize, Block)> = Vec::new();
    let mut title = None;
    for page in pages {
        let idx = page
            .metadata
            .and_then(|m| m.page_index)
            .ok_or_else(|| ParseError::Shape("page without metadata.page_index".into()))?;
        let page_no = idx + 1;
        for (n, b) in page
            .ocr
            .and_then(|o| o.blocks)
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let label = b.label.unwrap_or_default();
            if DROPPED.contains(&label.as_str()) {
                continue;
            }
            let content = b.content.unwrap_or_default().trim().to_string();
            let bbox = b.bbox.and_then(|v| <[f32; 4]>::try_from(v).ok());
            let made = match label.as_str() {
                "doc_title" => {
                    // The title is the document's name (shown in every citation), not a section:
                    // keep it as searchable text so it does not prefix every section path.
                    title.get_or_insert_with(|| content.clone());
                    block(BlockKind::Text, page_no, content, None, bbox)
                }
                "paragraph_title" => block(
                    BlockKind::Heading(heading_level(&content)),
                    page_no,
                    content,
                    None,
                    bbox,
                ),
                "display_formula" => block(
                    BlockKind::Equation,
                    page_no,
                    content.clone(),
                    Some(content),
                    bbox,
                ),
                "figure_title" => block(BlockKind::Caption, page_no, content, None, bbox),
                "table" => block(
                    BlockKind::Table,
                    page_no,
                    table_to_text(&content),
                    None,
                    bbox,
                ),
                "image" => block(BlockKind::Figure, page_no, String::new(), None, bbox),
                "chart" => block(BlockKind::Chart, page_no, String::new(), None, bbox),
                "reference_content" => block(BlockKind::Reference, page_no, content, None, bbox),
                "inline_formula" => {
                    block(BlockKind::Text, page_no, format!("${content}$"), None, bbox)
                }
                _ => block(BlockKind::Text, page_no, content, None, bbox),
            };
            let empty_ok = matches!(made.kind, BlockKind::Figure | BlockKind::Chart);
            if made.content.trim().is_empty() && !empty_ok {
                continue;
            }
            keyed.push((page_no, b.order.unwrap_or(i64::MAX), n, made));
        }
    }
    keyed.sort_by_key(|(p, o, n, _)| (*p, *o, *n));
    Ok(ParsedDoc {
        title: title.filter(|t| !t.is_empty()),
        blocks: keyed.into_iter().map(|k| k.3).collect(),
    })
}

pub fn from_markdown(text: &str) -> ParsedDoc {
    let mut lines = text.lines().peekable();
    // YAML front matter
    let first = lines.clone().find(|l| !l.trim().is_empty());
    if first.is_some_and(|l| l.trim() == "---") {
        let mut seen = false;
        for l in lines.by_ref() {
            if l.trim() == "---" {
                if seen {
                    break;
                }
                seen = true;
            }
        }
    }
    let mut doc = ParsedDoc::default();
    let mut para: Vec<String> = Vec::new();
    let flush = |para: &mut Vec<String>, doc: &mut ParsedDoc| {
        if !para.is_empty() {
            doc.blocks
                .push(block(BlockKind::Text, 1, para.join(" "), None, None));
            para.clear();
        }
    };
    while let Some(line) = lines.next() {
        let t = line.trim();
        if t.starts_with("```") {
            flush(&mut para, &mut doc);
            let mut code = Vec::new();
            for l in lines.by_ref() {
                if l.trim().starts_with("```") {
                    break;
                }
                code.push(l);
            }
            let body = code.join("\n");
            if !body.trim().is_empty() {
                doc.blocks.push(block(BlockKind::Text, 1, body, None, None));
            }
        } else if let Some(after_open) = t.strip_prefix("$$") {
            flush(&mut para, &mut doc);
            let latex = if t.len() >= 4 && t.ends_with("$$") {
                t[2..t.len() - 2].trim().to_string()
            } else {
                let mut inner = vec![after_open.trim().to_string()];
                for l in lines.by_ref() {
                    if l.trim().ends_with("$$") {
                        inner.push(l.trim().trim_end_matches("$$").trim().to_string());
                        break;
                    }
                    inner.push(l.trim().to_string());
                }
                inner
                    .into_iter()
                    .filter(|x| !x.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            if !latex.is_empty() {
                doc.blocks.push(block(
                    BlockKind::Equation,
                    1,
                    latex.clone(),
                    Some(latex),
                    None,
                ));
            }
        } else if let Some(level) = (1..=6u8)
            .rev()
            .find(|n| t.starts_with(&format!("{} ", "#".repeat(*n as usize))))
        {
            flush(&mut para, &mut doc);
            let title = t[level as usize..].trim().to_string();
            if level == 1 && doc.title.is_none() {
                doc.title = Some(title.clone());
            }
            doc.blocks
                .push(block(BlockKind::Heading(level), 1, title, None, None));
        } else if t.is_empty() {
            flush(&mut para, &mut doc);
        } else {
            para.push(t.to_string());
        }
    }
    flush(&mut para, &mut doc);
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a one-block-per-entry SDK document: (page_index, order, label, content).
    fn doc(blocks: &[(u32, u32, &str, &str)]) -> String {
        let mut pages: std::collections::BTreeMap<u32, Vec<String>> = Default::default();
        for (p, o, label, content) in blocks {
            pages.entry(*p).or_default().push(format!(
                r#"{{"order":{o},"label":"{label}","bbox":[10,20,110,60],"content":{}}}"#,
                serde_json::to_string(content).unwrap()
            ));
        }
        let ps: Vec<String> = pages
            .into_iter()
            .map(|(p, bs)| {
                format!(
                    r#"{{"metadata":{{"page_index":{p}}},"ocr":{{"image_width":1000,"image_height":1400,"blocks":[{}]}}}}"#,
                    bs.join(",")
                )
            })
            .collect();
        format!(r#"{{"status":"Success","pages":[{}]}}"#, ps.join(","))
    }

    fn kinds(d: &ParsedDoc) -> Vec<BlockKind> {
        d.blocks.iter().map(|b| b.kind).collect()
    }

    // ---- heading_level ----

    #[test]
    fn heading_level_follows_numbering() {
        assert_eq!(heading_level("Introduction"), 2);
        assert_eq!(heading_level("1. Introduction"), 2);
        assert_eq!(heading_level("2 Method"), 2);
        assert_eq!(heading_level("2.1 Setup"), 3);
        assert_eq!(heading_level("2.1. Setup"), 3);
        assert_eq!(heading_level("3.2.1 Details"), 4);
        assert_eq!(
            heading_level("2019 was a year"),
            2,
            "a year is not a section number"
        );
    }

    // ---- table_to_text ----

    #[test]
    fn table_html_becomes_text_with_separators() {
        let html =
            "<table><tr><td>Case</td><td>K</td></tr><tr><td>A</td><td>1.64</td></tr></table>";
        assert_eq!(table_to_text(html), "Case | K\nA | 1.64");
    }

    #[test]
    fn table_to_text_handles_headers_spans_and_entities() {
        let html = r#"<table><tr><th>p &amp; q</th><td rowspan="2">x</td></tr></table>"#;
        assert_eq!(table_to_text(html), "p & q | x");
        assert_eq!(table_to_text("plain text"), "plain text");
    }

    // ---- from_sdk_json ----

    #[test]
    fn labels_map_to_block_kinds_with_pages_and_boxes() {
        let json = doc(&[
            (0, 0, "doc_title", "A Study of Bubbles"),
            (0, 1, "abstract", "We study growth."),
            (0, 2, "paragraph_title", "2.1 Setup"),
            (0, 3, "text", "Plain text."),
            (0, 4, "display_formula", r"u=\frac{dR}{dt}"),
            (0, 5, "figure_title", "Fig. 1. Radius."),
            (
                1,
                0,
                "table",
                "<table><tr><td>a</td><td>b</td></tr></table>",
            ),
        ]);
        let d = from_sdk_json(&json).unwrap();
        assert_eq!(
            kinds(&d),
            vec![
                BlockKind::Text,
                BlockKind::Text,
                BlockKind::Heading(3),
                BlockKind::Text,
                BlockKind::Equation,
                BlockKind::Caption,
                BlockKind::Table,
            ]
        );
        assert_eq!(d.title.as_deref(), Some("A Study of Bubbles"));
        assert_eq!(d.blocks[4].latex.as_deref(), Some(r"u=\frac{dR}{dt}"));
        assert_eq!(d.blocks[0].page, 1);
        assert_eq!(d.blocks[6].page, 2, "page_index 1 is page 2");
        assert_eq!(d.blocks[3].bbox, Some([10.0, 20.0, 110.0, 60.0]));
        assert_eq!(d.blocks[6].content, "a | b");
    }

    #[test]
    fn running_furniture_is_dropped() {
        let json = doc(&[
            (0, 0, "header", "ON BUBBLE GROWTH"),
            (0, 1, "number", "659"),
            (0, 2, "text", "Body."),
            (0, 3, "display_formula", "x=1"),
            (0, 4, "formula_number", "(1)"),
            (0, 5, "footer", "Journal 1970"),
            (0, 6, "header_image", ""),
            (0, 7, "vision_footnote", "tiny"),
        ]);
        let d = from_sdk_json(&json).unwrap();
        assert_eq!(kinds(&d), vec![BlockKind::Text, BlockKind::Equation]);
    }

    #[test]
    fn images_and_charts_are_kept_as_empty_blocks_of_their_own_kind() {
        let json = doc(&[
            (0, 0, "image", ""),
            (
                0,
                1,
                "chart",
                "<table><tr><td>0</td><td>0</td></tr></table>",
            ),
        ]);
        let d = from_sdk_json(&json).unwrap();
        assert_eq!(kinds(&d), vec![BlockKind::Figure, BlockKind::Chart]);
        assert!(
            d.blocks.iter().all(|b| b.content.is_empty()),
            "chart table text is not trusted"
        );
        assert!(
            d.blocks.iter().all(|b| b.bbox.is_some()),
            "boxes kept for later figure work"
        );
    }

    #[test]
    fn references_and_unknown_labels() {
        let json = doc(&[
            (0, 0, "reference_content", "Smith (2000). A paper."),
            (0, 1, "mystery_label", "Some content"),
            (0, 2, "mystery_label", "   "),
            (0, 3, "inline_formula", r"R_{c}"),
        ]);
        let d = from_sdk_json(&json).unwrap();
        assert_eq!(
            kinds(&d),
            vec![BlockKind::Reference, BlockKind::Text, BlockKind::Text]
        );
        assert_eq!(
            d.blocks[2].content, "$R_{c}$",
            "standalone inline formula keeps math delimiters"
        );
    }

    #[test]
    fn blocks_are_sorted_by_page_then_order_regardless_of_input_order() {
        let json = doc(&[
            (1, 0, "text", "page two first"),
            (0, 5, "text", "page one last"),
            (0, 2, "text", "page one first"),
        ]);
        let d = from_sdk_json(&json).unwrap();
        let texts: Vec<_> = d.blocks.iter().map(|b| b.content.as_str()).collect();
        assert_eq!(
            texts,
            vec!["page one first", "page one last", "page two first"]
        );
    }

    #[test]
    fn title_is_none_without_a_doc_title() {
        let d = from_sdk_json(&doc(&[(0, 0, "text", "x")])).unwrap();
        assert_eq!(d.title, None);
    }

    #[test]
    fn malformed_input_is_an_error_not_a_panic() {
        assert!(matches!(
            from_sdk_json("not json"),
            Err(ParseError::Json(_))
        ));
        assert!(matches!(
            from_sdk_json(r#"{"status":"Success"}"#),
            Err(ParseError::Shape(_))
        ));
        assert!(matches!(
            from_sdk_json(r#"{"pages":[{"metadata":{}}]}"#),
            Err(ParseError::Shape(_))
        ));
    }

    #[test]
    fn pages_without_blocks_are_fine() {
        let json = r#"{"pages":[{"metadata":{"page_index":0},"ocr":{"blocks":[]}}]}"#;
        assert!(from_sdk_json(json).unwrap().blocks.is_empty());
    }

    #[test]
    fn parsed_blocks_feed_the_chunker_end_to_end() {
        let json = doc(&[
            (0, 0, "paragraph_title", "1 Model"),
            (0, 1, "text", "The velocity field is given by:"),
            (
                0,
                2,
                "display_formula",
                r"u=\frac{dR}{dt}\left(\frac{R}{r}\right)^{2}",
            ),
            (0, 3, "text", "where R is the radius."),
            (0, 4, "reference_content", "Ref entry"),
        ]);
        let d = from_sdk_json(&json).unwrap();
        let c = crate::chunk::chunk_blocks(&d.blocks, &crate::chunk::ChunkConfig::default());
        assert_eq!(c.chunks.len(), 1);
        assert_eq!(c.chunks[0].section_path, vec!["1 Model"]);
        assert!(!c.chunks[0].text.contains("Ref entry"));
        assert_eq!(c.equations.len(), 1);
        assert!(c.equations[0].before.contains("velocity field"));
        assert!(c.equations[0].after.starts_with("where R"));
    }

    // ---- from_markdown ----

    #[test]
    fn markdown_headings_paragraphs_and_title() {
        let d = from_markdown(
            "# My notes\n\nFirst para\nstill first.\n\n## Part two\n\nSecond para.\n",
        );
        assert_eq!(
            kinds(&d),
            vec![
                BlockKind::Heading(1),
                BlockKind::Text,
                BlockKind::Heading(2),
                BlockKind::Text
            ]
        );
        assert_eq!(d.title.as_deref(), Some("My notes"));
        assert_eq!(d.blocks[1].content, "First para still first.");
        assert!(d.blocks.iter().all(|b| b.page == 1 && b.bbox.is_none()));
    }

    #[test]
    fn markdown_display_math_becomes_equation_blocks() {
        let d = from_markdown("Intro.\n\n$$ E = mc^2 $$\n\n$$\n\\nabla \\cdot u = 0\n$$\n\nOutro.");
        assert_eq!(
            kinds(&d),
            vec![
                BlockKind::Text,
                BlockKind::Equation,
                BlockKind::Equation,
                BlockKind::Text
            ]
        );
        assert_eq!(d.blocks[1].latex.as_deref(), Some("E = mc^2"));
        assert_eq!(d.blocks[2].latex.as_deref(), Some(r"\nabla \cdot u = 0"));
    }

    #[test]
    fn markdown_front_matter_and_code_fences() {
        let d = from_markdown("---\ntags: [a]\n---\n\nBody.\n\n```\n# not a heading\n```\n");
        assert_eq!(d.blocks.len(), 2);
        assert_eq!(d.blocks[0].content, "Body.");
        assert_eq!(d.blocks[1].kind, BlockKind::Text);
        assert!(d.blocks[1].content.contains("# not a heading"));
        assert_eq!(d.title, None);
    }

    #[test]
    fn markdown_without_headings_or_with_empty_input() {
        assert!(from_markdown("").blocks.is_empty());
        assert!(from_markdown("\n\n  \n").blocks.is_empty());
        assert_eq!(from_markdown("just a line").blocks.len(), 1);
    }
}
