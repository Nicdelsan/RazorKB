//! Section-aware chunking of parsed document blocks.
//!
//! Guarantees (see tests):
//! - a chunk never spans two sections (headings are hard boundaries);
//! - an equation is atomic: it appears whole in exactly one chunk;
//! - a lead-in line ending in `:` stays with its equation, and a following
//!   "where ..." sentence stays with it too, even if that exceeds the size cap;
//! - oversized paragraphs are split at sentence boundaries, never inside `$...$`;
//! - every equation is also reported with its surrounding text, for lookup.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// Section heading; the value is the level (1 = top).
    Heading(u8),
    Text,
    Equation,
    Figure,
    Table,
    Caption,
    /// A data plot (the parser labelled it `chart`); empty content, kept for figure extraction.
    Chart,
    /// Bibliography entry; kept in the block list for provenance but never chunked or indexed.
    Reference,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub kind: BlockKind,
    pub page: u32,
    pub content: String,
    /// LaTeX for equation blocks; preferred over `content` when present.
    pub latex: Option<String>,
    /// Page-space bounding box `[x0, y0, x1, y1]`, kept for provenance.
    pub bbox: Option<[f32; 4]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Flush a chunk once it reaches this many (estimated) tokens.
    pub target_tokens: usize,
    /// Never grow a chunk beyond this, except for atomic/glued units.
    pub max_tokens: usize,
    /// Max characters of surrounding text kept on each side of an equation.
    pub context_chars: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            target_tokens: 400,
            max_tokens: 500,
            context_chars: 600,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub text: String,
    /// Heading titles from outermost to innermost; empty before the first heading.
    pub section_path: Vec<String>,
    pub page_start: u32,
    pub page_end: u32,
    /// Indices into the input block slice this chunk was built from (ascending, unique).
    pub blocks: Vec<usize>,
    /// Indices into `Chunked::equations` for equations contained in this chunk.
    pub equation_ids: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Equation {
    pub latex: String,
    pub page: u32,
    pub chunk_index: usize,
    pub section_path: Vec<String>,
    /// Nearest preceding text in the same section (tail, at most `context_chars`).
    pub before: String,
    /// Nearest following text in the same section (head, at most `context_chars`).
    pub after: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Chunked {
    pub chunks: Vec<Chunk>,
    pub equations: Vec<Equation>,
}

/// Cheap, deterministic token estimate (~4 chars per token, rounded up).
pub fn estimate_tokens(s: &str) -> usize {
    s.chars().count().div_ceil(4)
}

/// Lowercase tokens after which a period does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "fig", "figs", "eq", "eqs", "al", "e.g", "i.e", "vs", "ref", "refs", "sec", "no", "cf",
    "approx",
];

fn ends_with_abbreviation(prefix: &str) -> bool {
    let token = prefix.rsplit(char::is_whitespace).next().unwrap_or("");
    let token = token
        .trim_start_matches(['(', '[', '"', '\''])
        .to_lowercase();
    ABBREVIATIONS.contains(&token.as_str())
}

/// Split prose into sentences. Does not split inside `$...$` math, after common
/// abbreviations ("Fig.", "Eq.", "et al.", "e.g."), or before a lowercase start.
/// Joining the result with a single space reproduces the input (single-spaced).
pub fn split_sentences(s: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut out = Vec::new();
    let mut start = 0usize; // byte offset of the current sentence
    let mut in_math = false;
    let mut i = 0usize;
    while i < chars.len() {
        let (pos, c) = chars[i];
        if c == '$' && !(i > 0 && chars[i - 1].1 == '\\') {
            in_math = !in_math;
        } else if !in_math && matches!(c, '.' | '?' | '!') {
            let followed_by_space = chars.get(i + 1).is_some_and(|&(_, w)| w.is_whitespace());
            if followed_by_space {
                let mut j = i + 1;
                while j < chars.len() && chars[j].1.is_whitespace() {
                    j += 1;
                }
                let next_is_upper = j < chars.len() && chars[j].1.is_uppercase();
                let abbreviation = c == '.' && ends_with_abbreviation(&s[start..pos]);
                if next_is_upper && !abbreviation {
                    out.push(s[start..pos + c.len_utf8()].trim().to_string());
                    start = chars[j].0;
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// One indivisible piece fed to the packer: a paragraph, a sentence of an
/// oversized paragraph, or an equation.
struct Unit {
    text: String,
    block: usize,
    page: u32,
    /// `Some` for equations.
    latex: Option<String>,
    /// First unit produced from its source block.
    block_start: bool,
}

fn starts_with_where(text: &str) -> bool {
    text.trim_start()
        .split(|c: char| !c.is_alphabetic())
        .next()
        .is_some_and(|w| w.eq_ignore_ascii_case("where"))
}

/// Should `next` stay in the same chunk as `prev` regardless of size limits?
fn glued(prev: &Unit, next: &Unit) -> bool {
    let lead_in =
        next.latex.is_some() && prev.latex.is_none() && prev.text.trim_end().ends_with(':');
    let where_clause = prev.latex.is_some()
        && next.latex.is_none()
        && next.block_start
        && starts_with_where(&next.text);
    lead_in || where_clause
}

struct Builder {
    text: String,
    chars: usize,
    blocks: Vec<usize>,
    page_start: u32,
    page_end: u32,
    equation_ids: Vec<usize>,
}

impl Builder {
    fn new(u: &Unit) -> Self {
        Self {
            text: u.text.clone(),
            chars: u.text.chars().count(),
            blocks: vec![u.block],
            page_start: u.page,
            page_end: u.page,
            equation_ids: Vec::new(),
        }
    }

    fn push(&mut self, sep: &str, u: &Unit) {
        self.text.push_str(sep);
        self.text.push_str(&u.text);
        self.chars += sep.chars().count() + u.text.chars().count();
        if self.blocks.last() != Some(&u.block) {
            self.blocks.push(u.block);
        }
        self.page_start = self.page_start.min(u.page);
        self.page_end = self.page_end.max(u.page);
    }

    fn finish(self, path: &[String], out: &mut Chunked) {
        out.chunks.push(Chunk {
            text: self.text,
            section_path: path.to_vec(),
            page_start: self.page_start,
            page_end: self.page_end,
            blocks: self.blocks,
            equation_ids: self.equation_ids,
        });
    }
}

fn is_text_like(b: &Block) -> bool {
    !matches!(
        b.kind,
        BlockKind::Heading(_) | BlockKind::Equation | BlockKind::Reference
    ) && !b.content.trim().is_empty()
}

fn tail_chars(s: &str, n: usize) -> String {
    let total = s.chars().count();
    s.chars().skip(total.saturating_sub(n)).collect()
}

fn head_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

struct Section {
    path: Vec<String>,
    blocks: Vec<usize>,
}

pub fn chunk_blocks(blocks: &[Block], cfg: &ChunkConfig) -> Chunked {
    let mut stack: Vec<(u8, String)> = Vec::new();
    let mut sections = vec![Section {
        path: Vec::new(),
        blocks: Vec::new(),
    }];
    for (i, b) in blocks.iter().enumerate() {
        if let BlockKind::Heading(level) = b.kind {
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, b.content.trim().to_string()));
            sections.push(Section {
                path: stack.iter().map(|(_, t)| t.clone()).collect(),
                blocks: Vec::new(),
            });
        } else if let Some(s) = sections.last_mut() {
            s.blocks.push(i);
        }
    }

    let mut out = Chunked::default();
    for sec in &sections {
        chunk_section(blocks, sec, cfg, &mut out);
    }
    out
}

fn section_units(blocks: &[Block], sec: &Section, cfg: &ChunkConfig) -> Vec<Unit> {
    let mut units = Vec::new();
    for &bi in &sec.blocks {
        let b = &blocks[bi];
        if b.kind == BlockKind::Equation {
            let latex = b.latex.as_deref().unwrap_or(&b.content).trim();
            if !latex.is_empty() {
                units.push(Unit {
                    text: format!("$${latex}$$"),
                    block: bi,
                    page: b.page,
                    latex: Some(latex.to_string()),
                    block_start: true,
                });
            }
            continue;
        }
        if b.kind == BlockKind::Reference {
            continue;
        }
        let t = b.content.trim();
        if t.is_empty() {
            continue;
        }
        if estimate_tokens(t) > cfg.max_tokens {
            for (k, s) in split_sentences(t).into_iter().enumerate() {
                units.push(Unit {
                    text: s,
                    block: bi,
                    page: b.page,
                    latex: None,
                    block_start: k == 0,
                });
            }
        } else {
            units.push(Unit {
                text: t.to_string(),
                block: bi,
                page: b.page,
                latex: None,
                block_start: true,
            });
        }
    }
    units
}

/// Nearest text before/after the equation block, within the section only.
fn equation_context(blocks: &[Block], sec: &Section, block: usize, n: usize) -> (String, String) {
    let pos = sec.blocks.iter().position(|&b| b == block).unwrap_or(0);
    let before = sec.blocks[..pos]
        .iter()
        .rev()
        .map(|&i| &blocks[i])
        .find(|b| is_text_like(b))
        .map(|b| tail_chars(b.content.trim(), n))
        .unwrap_or_default();
    let after = sec.blocks[pos + 1..]
        .iter()
        .map(|&i| &blocks[i])
        .find(|b| is_text_like(b))
        .map(|b| head_chars(b.content.trim(), n))
        .unwrap_or_default();
    (before, after)
}

fn chunk_section(blocks: &[Block], sec: &Section, cfg: &ChunkConfig, out: &mut Chunked) {
    let units = section_units(blocks, sec, cfg);
    let mut cur: Option<Builder> = None;
    let mut prev: Option<&Unit> = None;

    for u in &units {
        let sep = match prev {
            Some(p) if p.block == u.block => " ",
            _ => "\n\n",
        };
        if let (Some(c), Some(p)) = (cur.as_ref(), prev) {
            let projected = (c.chars + sep.len() + u.text.chars().count()).div_ceil(4);
            let full = c.chars.div_ceil(4) >= cfg.target_tokens || projected > cfg.max_tokens;
            if full
                && !glued(p, u)
                && let Some(done) = cur.take()
            {
                done.finish(&sec.path, out);
            }
        }
        match cur.as_mut() {
            Some(c) => c.push(sep, u),
            None => cur = Some(Builder::new(u)),
        }
        if let Some(latex) = &u.latex {
            let (before, after) = equation_context(blocks, sec, u.block, cfg.context_chars);
            let id = out.equations.len();
            out.equations.push(Equation {
                latex: latex.clone(),
                page: u.page,
                chunk_index: out.chunks.len(), // the builder is not flushed yet
                section_path: sec.path.clone(),
                before,
                after,
            });
            if let Some(c) = cur.as_mut() {
                c.equation_ids.push(id);
            }
        }
        prev = Some(u);
    }
    if let Some(done) = cur {
        done.finish(&sec.path, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(kind: BlockKind, page: u32, content: &str) -> Block {
        Block {
            kind,
            page,
            content: content.into(),
            latex: None,
            bbox: None,
        }
    }
    fn text(page: u32, s: &str) -> Block {
        blk(BlockKind::Text, page, s)
    }
    fn heading(level: u8, s: &str) -> Block {
        blk(BlockKind::Heading(level), 1, s)
    }
    fn eq(page: u32, latex: &str) -> Block {
        Block {
            latex: Some(latex.into()),
            ..blk(BlockKind::Equation, page, "garbled ocr text")
        }
    }
    fn rendered(latex: &str) -> String {
        format!("$${latex}$$")
    }
    fn sentence_para(n: usize) -> String {
        (0..n)
            .map(|i| format!("Sentence number {i} is here."))
            .collect::<Vec<_>>()
            .join(" ")
    }
    /// ~target 40 / max 60 tokens: small enough to exercise boundaries cheaply.
    fn small() -> ChunkConfig {
        ChunkConfig {
            target_tokens: 40,
            max_tokens: 60,
            context_chars: 600,
        }
    }
    fn count_containing(c: &Chunked, needle: &str) -> usize {
        c.chunks
            .iter()
            .filter(|ch| ch.text.contains(needle))
            .count()
    }

    // ---- estimate_tokens ----

    #[test]
    fn estimate_tokens_is_ceil_chars_over_four() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
    }

    // ---- split_sentences ----

    #[test]
    fn split_sentences_basic() {
        assert_eq!(
            split_sentences("First one. Second one? Third one!"),
            vec!["First one.", "Second one?", "Third one!"]
        );
    }

    #[test]
    fn split_sentences_keeps_abbreviations_together() {
        assert_eq!(split_sentences("See Fig. 3 for details. Next.").len(), 2);
        assert_eq!(
            split_sentences("As Smith et al. showed, it holds. Done.").len(),
            2
        );
        assert_eq!(split_sentences("Using Eq. (2) we get x. Then y.").len(), 2);
        assert_eq!(split_sentences("Fig. A shows it. Yes.").len(), 2);
    }

    #[test]
    fn split_sentences_does_not_split_inside_math() {
        let got = split_sentences("Let $x = a. B$ be given. Next one.");
        assert_eq!(got, vec!["Let $x = a. B$ be given.", "Next one."]);
    }

    #[test]
    fn split_sentences_no_terminal_punctuation_is_one_sentence() {
        assert_eq!(split_sentences("just a fragment"), vec!["just a fragment"]);
        assert!(split_sentences("").is_empty());
    }

    // ---- chunk_blocks: basics ----

    #[test]
    fn empty_input_gives_empty_output() {
        assert_eq!(
            chunk_blocks(&[], &ChunkConfig::default()),
            Chunked::default()
        );
    }

    #[test]
    fn whitespace_only_blocks_are_skipped() {
        let got = chunk_blocks(
            &[text(1, "  \n "), text(1, "Real text.")],
            &ChunkConfig::default(),
        );
        assert_eq!(got.chunks.len(), 1);
        assert_eq!(got.chunks[0].text, "Real text.");
        assert_eq!(got.chunks[0].blocks, vec![1]);
    }

    #[test]
    fn small_section_is_one_chunk_with_paragraphs_joined() {
        let blocks = [text(1, "Para one."), text(1, "Para two.")];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.chunks.len(), 1);
        assert_eq!(got.chunks[0].text, "Para one.\n\nPara two.");
        assert_eq!(got.chunks[0].blocks, vec![0, 1]);
    }

    #[test]
    fn chunk_reports_page_span() {
        let blocks = [text(3, "On page three."), text(4, "On page four.")];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.chunks.len(), 1);
        assert_eq!((got.chunks[0].page_start, got.chunks[0].page_end), (3, 4));
    }

    #[test]
    fn caption_and_table_text_is_kept_and_empty_figure_is_dropped() {
        let blocks = [
            blk(BlockKind::Caption, 1, "Figure 1: Bubble radius over time."),
            blk(BlockKind::Figure, 1, ""),
            blk(BlockKind::Table, 1, "Table 1: Fluid properties."),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.chunks.len(), 1);
        assert!(got.chunks[0].text.contains("Bubble radius over time"));
        assert!(got.chunks[0].text.contains("Fluid properties"));
        assert_eq!(got.chunks[0].blocks, vec![0, 2]);
    }

    #[test]
    fn references_are_not_chunked_or_used_as_equation_context() {
        let blocks = [
            text(1, "Body text."),
            eq(1, "a=b"),
            blk(
                BlockKind::Reference,
                2,
                "Smith, J. (2000). A paper. Journal.",
            ),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.chunks.len(), 1);
        assert!(!got.chunks[0].text.contains("Smith"));
        assert_eq!(got.chunks[0].blocks, vec![0, 1]);
        assert_eq!(
            got.equations[0].after, "",
            "reference must not become context"
        );
    }

    #[test]
    fn output_is_deterministic() {
        let blocks = [
            heading(1, "Intro"),
            text(1, &sentence_para(60)),
            eq(1, "a=b"),
            text(2, "where a is x."),
        ];
        let cfg = small();
        assert_eq!(chunk_blocks(&blocks, &cfg), chunk_blocks(&blocks, &cfg));
    }

    // ---- sections ----

    #[test]
    fn chunks_never_cross_headings_and_carry_section_path() {
        let blocks = [
            text(1, "Preamble text."),
            heading(1, "Intro"),
            text(1, "Intro text."),
            heading(2, "Setup"),
            text(1, "Setup text."),
            heading(2, "Method"),
            text(2, "Method text."),
            heading(1, "Results"),
            text(3, "Results text."),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        let paths: Vec<Vec<&str>> = got
            .chunks
            .iter()
            .map(|c| c.section_path.iter().map(String::as_str).collect())
            .collect();
        assert_eq!(
            paths,
            vec![
                vec![],
                vec!["Intro"],
                vec!["Intro", "Setup"],
                vec!["Intro", "Method"],
                vec!["Results"],
            ]
        );
        for c in &got.chunks {
            assert_eq!(c.text.matches("text.").count(), 1, "one section per chunk");
        }
    }

    #[test]
    fn heading_title_is_not_duplicated_into_chunk_text() {
        let got = chunk_blocks(
            &[heading(1, "Intro"), text(1, "Body.")],
            &ChunkConfig::default(),
        );
        assert_eq!(got.chunks.len(), 1);
        assert_eq!(got.chunks[0].text, "Body.");
        assert_eq!(got.chunks[0].blocks, vec![1]);
    }

    #[test]
    fn heading_with_no_body_produces_no_chunk() {
        let got = chunk_blocks(
            &[heading(1, "Empty"), heading(1, "Next"), text(1, "x.")],
            &ChunkConfig::default(),
        );
        assert_eq!(got.chunks.len(), 1);
        assert_eq!(got.chunks[0].section_path, vec!["Next"]);
    }

    // ---- sizing / splitting ----

    #[test]
    fn many_paragraphs_are_grouped_within_max_and_never_split() {
        let paras: Vec<String> = (0..20).map(|_| sentence_para(15)).collect();
        let blocks: Vec<Block> = paras.iter().map(|p| text(1, p)).collect();
        let cfg = ChunkConfig::default();
        let got = chunk_blocks(&blocks, &cfg);
        assert!(got.chunks.len() >= 2);
        for c in &got.chunks {
            assert!(estimate_tokens(&c.text) <= cfg.max_tokens, "chunk over max");
        }
        for p in &paras {
            // Identical paragraphs may legitimately appear in several chunks; check
            // total occurrences equal the number of identical input paragraphs.
            let total: usize = got
                .chunks
                .iter()
                .map(|c| c.text.matches(p.as_str()).count())
                .sum();
            assert_eq!(total, paras.len(), "paragraph split or lost");
        }
    }

    #[test]
    fn oversized_paragraph_splits_at_sentence_boundaries() {
        let para = sentence_para(200);
        let cfg = ChunkConfig::default();
        let got = chunk_blocks(&[text(1, &para)], &cfg);
        assert!(got.chunks.len() >= 3);
        for c in &got.chunks {
            assert!(estimate_tokens(&c.text) <= cfg.max_tokens);
            assert!(c.text.ends_with('.'), "cut mid-sentence: {:?}", c.text);
            assert_eq!(c.blocks, vec![0]);
        }
        let joined = got
            .chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(joined, para, "no text lost or reordered");
    }

    // ---- equations ----

    #[test]
    fn equation_is_atomic_and_uses_latex_field() {
        let latex = "\\frac{\\partial u}{\\partial t} + u \\cdot \\nabla u = -\\nabla p";
        let blocks = [
            text(1, "Intro sentence."),
            eq(1, latex),
            text(1, "Outro sentence."),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(count_containing(&got, &rendered(latex)), 1);
        assert!(!got.chunks[0].text.contains("garbled ocr text"));
    }

    #[test]
    fn equation_without_latex_falls_back_to_content() {
        let b = blk(BlockKind::Equation, 1, "E = mc^2");
        let got = chunk_blocks(&[b], &ChunkConfig::default());
        assert_eq!(got.chunks[0].text, "$$E = mc^2$$");
        assert_eq!(got.equations[0].latex, "E = mc^2");
    }

    #[test]
    fn oversized_equation_gets_its_own_unsplit_chunk() {
        let latex = "x".repeat(400); // ~100 tokens > small().max_tokens
        let blocks = [
            text(1, "Before the equation."),
            eq(1, &latex),
            text(1, "After the equation."),
        ];
        let got = chunk_blocks(&blocks, &small());
        let holder: Vec<_> = got
            .chunks
            .iter()
            .filter(|c| c.text.contains(&latex))
            .collect();
        assert_eq!(holder.len(), 1);
        assert_eq!(holder[0].text, rendered(&latex));
    }

    #[test]
    fn equations_are_never_split_even_across_many_small_chunks() {
        let mut blocks = Vec::new();
        let mut latexes = Vec::new();
        for i in 0..12 {
            blocks.push(text(1, &sentence_para(8)));
            let l = format!("f_{i}(x) = \\int_0^{i} g(t)\\,dt + {}", "y".repeat(60));
            blocks.push(eq(1, &l));
            latexes.push(l);
        }
        let got = chunk_blocks(&blocks, &small());
        for l in &latexes {
            assert_eq!(count_containing(&got, &rendered(l)), 1);
        }
        assert_eq!(got.equations.len(), 12);
    }

    #[test]
    fn lead_in_ending_with_colon_stays_with_equation() {
        let lead = format!("{} The governing equation is:", sentence_para(5)); // ~50 tokens
        let latex = "z".repeat(120); // ~30 tokens; lead + eq > max
        let blocks = [text(1, &lead), eq(1, &latex)];
        let got = chunk_blocks(&blocks, &small());
        assert_eq!(
            got.chunks.len(),
            1,
            "lead-in and equation must not be separated"
        );
        assert!(got.chunks[0].text.contains("is:"));
        assert!(got.chunks[0].text.contains(&latex));
    }

    #[test]
    fn where_clause_after_equation_stays_with_equation() {
        let latex = "z".repeat(120); // ~30 tokens
        let after = format!("where {}", sentence_para(5)); // ~50 tokens; eq + after > max
        let blocks = [text(1, &sentence_para(8)), eq(1, &latex), text(1, &after)];
        let got = chunk_blocks(&blocks, &small());
        let holder = got.chunks.iter().find(|c| c.text.contains(&latex)).unwrap();
        assert!(
            holder.text.contains("where Sentence number 0"),
            "where-clause detached"
        );
    }

    #[test]
    fn plain_text_after_equation_is_not_glued() {
        let latex = "z".repeat(120);
        let after = format!("Furthermore {}", sentence_para(5));
        let blocks = [eq(1, &latex), text(1, &after)];
        let got = chunk_blocks(&blocks, &small());
        assert_eq!(got.chunks.len(), 2);
    }

    #[test]
    fn equation_records_point_back_to_their_chunk() {
        let blocks = [
            heading(1, "Model"),
            text(2, "Intro."),
            eq(2, "a=b"),
            text(2, "Outro."),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.equations.len(), 1);
        let e = &got.equations[0];
        assert_eq!(e.latex, "a=b");
        assert_eq!(e.page, 2);
        assert_eq!(e.section_path, vec!["Model"]);
        assert!(got.chunks[e.chunk_index].text.contains("$$a=b$$"));
        assert_eq!(got.chunks[e.chunk_index].equation_ids, vec![0]);
    }

    // ---- equation context ----

    #[test]
    fn equation_context_is_nearest_text_truncated_to_context_chars() {
        let cfg = ChunkConfig {
            context_chars: 10,
            ..ChunkConfig::default()
        };
        let blocks = [
            heading(1, "A"),
            text(1, "0123456789ABCDEFGHIJ"),
            eq(1, "x=1"),
            text(1, "KLMNOPQRSTuvwxyz"),
        ];
        let got = chunk_blocks(&blocks, &cfg);
        assert_eq!(got.equations[0].before, "ABCDEFGHIJ"); // tail
        assert_eq!(got.equations[0].after, "KLMNOPQRST"); // head
    }

    #[test]
    fn equation_context_does_not_leak_across_headings() {
        let blocks = [
            text(1, "Text in section one."),
            heading(1, "Two"),
            eq(1, "x=1"),
            heading(1, "Three"),
            text(1, "Text in section three."),
        ];
        let got = chunk_blocks(&blocks, &ChunkConfig::default());
        assert_eq!(got.equations[0].before, "");
        assert_eq!(got.equations[0].after, "");
    }

    #[test]
    fn equation_context_truncation_respects_char_boundaries() {
        let cfg = ChunkConfig {
            context_chars: 3,
            ..ChunkConfig::default()
        };
        let blocks = [text(1, "αβγδε"), eq(1, "x"), text(1, "ζηθικ")];
        let got = chunk_blocks(&blocks, &cfg);
        assert_eq!(got.equations[0].before, "γδε");
        assert_eq!(got.equations[0].after, "ζηθ");
    }
}
